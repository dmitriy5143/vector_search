"""Generate the offline memory dashboard from the scaling, bank and Triton results."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODES = ("unique", "overwrite")
LENGTHS = (16, 32, 64, 128, 256, 512, 1024)
NAMES = ("gdn2", "gdn", "gdn_mlp", "delta", "attention", "fresh", "ring8")


def scan_data(raw, summary, weights_digest):
    """Check all paired measurements instead of dividing the two reported medians."""
    n = raw["repetitions"]
    lengths = (16, 64, 256, 1024)
    batches = (1, 16)
    if n != 15 or len(summary) != len(MODES) * len(lengths) * len(batches):
        raise ValueError("Unexpected scan dimensions")
    if raw["sha256"]["weights.npz"] != weights_digest or raw["environment"]["model"] != "Tesla T4":
        raise ValueError("Scan device or weight mismatch")
    rows = {m: {str(b): [None] * len(lengths) for b in batches} for m in MODES}
    for actual, report in zip(raw["rows"], summary, strict=True):
        group = rows[actual["mode"]][str(actual["batch"])]
        j = lengths.index(actual["length"])
        shared = ("mode", "batch", "length", "peak_extra_bytes", "check")
        if group[j] is not None or any(actual[key] != report[key] for key in shared):
            raise ValueError("Scan row mismatch")
        if actual["check"]["queries"] != 16 * actual["batch"] or actual["check"]["flips"]:
            raise ValueError("Scan predictions disagree")
        for key in (
            "gate",
            "read",
            "attention",
            "torch_total",
            "triton_total",
            "torch_scan",
            "triton_scan",
        ):
            values = actual["us"][key]
            if (
                len(values) != n
                or min(values) <= 0
                or statistics.median(values) != report["median_us"][key]
            ):
                raise ValueError(f"Invalid scan timing for {key}")
        for stage in ("scan", "total"):
            ref = actual["us"][f"torch_{stage}"]
            kernel = actual["us"][f"triton_{stage}"]
            pairs = [a / b for a, b in zip(ref, kernel, strict=True)]
            if (
                statistics.median(pairs) != report[f"{stage}_speedup"]
                or sum(r > 1 for r in pairs) != report[f"{stage}_wins"]
            ):
                raise ValueError(f"Invalid paired speedup for {stage}")
        group[j] = report
    return {
        "rows": rows,
        "lengths": lengths,
        "batches": batches,
        "environment": raw["environment"],
        "repetitions": n,
    }


def load_data():
    sources = {}

    def load(name):
        raw = (HERE.parent / name).read_bytes()
        sources[name] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    def series(data):
        rows = {(r["mode"], r["length"]): r for r in data["rows"]}
        index = {(m, n) for m in MODES for n in LENGTHS}
        if set(rows) != index or len(data["rows"]) != len(index):
            raise ValueError("Missing or repeated experiment")
        return {m: [rows[m, n] for n in LENGTHS] for m in MODES}

    quality = load("scaling/quality.json")
    temperature = load("scaling/temperature.json")
    banks = load("banks/summary.json")
    comparison = load("banks/temperature.json")
    compact = load("banks/compact.json")
    for mode in MODES:
        for query in ("exact", "noisy"):
            k = f"{mode}_{query}"
            for method in ("gdn", "gdn2"):
                score = banks["results"][k]["accuracy"][method + "_16"]
                if abs(score - comparison["results"][k][method]) > 1e-12:
                    raise ValueError(f"{k} {method} mismatch")
            if not 0 <= compact[mode][query] <= 1:
                raise ValueError("Invalid accuracy")

    scan = scan_data(load("scan/cuda.json"), load("scan/summary.json"), banks["weight_digest"])
    profiles = {}
    for dev in ("cpu", "cuda"):
        log = load(f"scaling/{dev}.json")
        if log["weights_sha256"] != banks["weight_digest"] or log["device"] != dev:
            raise ValueError("Device or weight mismatch")
        if log["queries"] != quality["queries_per_stream"] or log["repetitions"] != 7:
            raise ValueError("Unexpected timing protocol")
        results = {m: [{} for _ in LENGTHS] for m in MODES}
        if len(log["rows"]) != len(MODES) * len(LENGTHS) * len(NAMES):
            raise ValueError("Wrong number of timing rows")
        for record in log["rows"]:
            row = dict(zip(log["columns"], record, strict=True))
            target = results[row["mode"]][LENGTHS.index(row["length"])]
            if row["method"] not in NAMES or row["method"] in target or row["changed_labels"]:
                raise ValueError("Unexpected timing row")
            write = statistics.median(row["write_ns"])
            read = statistics.median(row["read_ns"])
            target[row["method"]] = {
                "write": write / 1e6,
                "read": read / 1e3,
                "state": row["state_bytes"] / 1024,
                "wps": row["length"] * 1e9 / write,
                "qps": log["queries"] * 1e9 / read,
                "peakW": row["write_peak_extra_bytes"] / 1024 if dev == "cuda" else None,
                "peakR": row["read_peak_extra_bytes"] / 1024 if dev == "cuda" else None,
            }
        profiles[dev] = results
    if any(
        profiles["cpu"][m][j][k]["state"] != profiles["cuda"][m][j][k]["state"]
        for m in MODES
        for j in range(len(LENGTHS))
        for k in NAMES
    ):
        raise ValueError("CPU and CUDA recorded different memory sizes")
    return {
        "sources": sources,
        "scan": scan,
        "lengths": LENGTHS,
        "accuracy": series(quality),
        "age": quality["age_bins_half_open"],
        "temperature": series(temperature),
        "scales": temperature["multipliers"],
        "bench": profiles,
        "banks": banks["results"],
        "bankScale": comparison["results"],
        "compact": compact,
        "streams": quality["streams"],
        "queries": quality["queries_per_stream"],
    }


def render():
    payload = json.dumps(load_data(), allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    return PAGE.replace("{{DATA}}", payload)


PAGE = r"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Ассоциативная память · ODS NLP</title>
<style>
:root{color-scheme:light;--text:#142f41;--muted:#536879;--edge:#d9e3e5;--green:#00695d;--light:#e3f4ed;--paper:#fff;--bg:#f4f7f7}
*{box-sizing:border-box}
body{margin:0;color:var(--text);background:var(--bg);font:15px/1.48 -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1190px,96vw);margin:auto;padding:23px 10px 24px}
header,.pair,.actions,.numbers,.chips,.controls,.choice,.brand,.legend,.linehead{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,.pair,.controls,.linehead{justify-content:space-between}
.brand{font-size:12px;font-weight:700;color:var(--green);letter-spacing:.11em}
header p,.eyebrow{font-size:12px;color:var(--muted)}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(23px,3vw,34px);line-height:1.16;letter-spacing:-.03em;margin:8px 0 14px}
h2{font-size:21px;font-weight:650;letter-spacing:-.015em;line-height:1.27}
h3{font-size:16px;line-height:1.4}
button,select{font:inherit;color:inherit;cursor:pointer;background:transparent;border:0;border-radius:6px;min-height:34px;padding:6px 12px}
button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #1b71aa;outline-offset:3px}
button:hover,select:hover{background:#e5efee}
button[aria-pressed=true]{background:var(--text);color:white}
nav{display:flex;gap:3px;flex-wrap:wrap;font-weight:550;font-size:15px;border-bottom:1px solid var(--edge)}
nav button{padding:9px 14px;border-radius:5px 5px 0 0;border-bottom:3px solid transparent}
nav button[aria-pressed=true]{color:var(--green);background:transparent;border-color:var(--green)}
.controls{padding:15px 0}
.chips{gap:3px;border:1px solid var(--edge);background:var(--paper);border-radius:8px;padding:3px;font-size:13px;font-weight:550}
.chips button{padding:4px 11px;min-height:30px}
.choice{gap:8px;font-size:13px;color:var(--muted)}
.choice .chips{color:var(--text)}
.numbers{gap:5px}
select{border:1px solid var(--edge);background:var(--paper);font-size:13px}
.layout{display:grid;grid-template-columns: minmax(0,1.53fr) minmax(0,1fr);gap:14px;align-items:stretch}
.card,details{border:1px solid var(--edge);border-radius:14px;background:var(--paper);min-width:0}
.card{padding:20px}
.kicker{font-size:11px;font-weight:690;text-transform:uppercase;letter-spacing:.09em;color:var(--green);margin-bottom:6px}
.note{font-size:13px;color:var(--muted);margin:7px 0 0}
.sub{font-size:14px;color:var(--muted);margin-top:5px}
.legend{gap:10px 17px;font-size:13px;margin:9px 0 0}
.legend span,.method{display:inline-flex;align-items:center;gap:6px}
.swatch{width:9px;height:9px;border-radius:50%;display:inline-block;background:var(--c);flex-shrink:0}
.legend i{width:19px;border-top:3px solid var(--c)}
.plot{display:block;width:100%;margin:12px auto 0;overflow:visible}
.plot text{font-size:13px;fill:var(--muted)}
.plot .pick{cursor:pointer;fill:transparent}
.plot .pick:hover{fill:#4ab8a420}
table{width:100%;border-collapse:collapse;font-size:14px;margin:9px 0 0}
th,td{text-align:right;border-bottom:1px solid #e8eded;padding:8px 5px;line-height:1.38}
th{font-size:12px;font-weight:550;color:var(--muted);vertical-align:bottom}
td:first-child,th:first-child{text-align:left}
tbody tr:last-child td{border-bottom:0}
.accent{font-weight:650;color:var(--green);background:#eff9f5}
.data td:last-child{white-space:nowrap;font-weight:600}
.data td:nth-child(2){width:40%}
.track{height:7px;border-radius:3px;background:#edf2f2;overflow:hidden}
.track i{display:block;height:100%;background:var(--c);border-radius:3px}
.result{padding:13px 15px;background:#eef7f4;border-left:3px solid var(--green);margin-top:14px;font-size:14px;border-radius:0 6px 6px 0}
.result b{color:var(--green)}
.result p+p{margin-top:5px}
.more{margin-top:13px}
details{margin-top:13px;font-size:14px}
summary{cursor:pointer;font-weight:600;padding:11px 16px}
details section{padding:0 16px 14px}
.scroll{overflow-x:auto}
.box{padding:16px 0;border-bottom:1px solid var(--edge)}
.box:last-child{border:0}
.box .track{height:10px;margin-top:8px}
.big{font-size:clamp(21px,3vw,36px);font-weight:650;letter-spacing:-.025em;color:var(--green);white-space:nowrap}
.dim{color:var(--muted);font-size:13px}
footer{color:var(--muted);font-size:12px;margin-top:14px;overflow-wrap:anywhere}
footer details{font-size:12px;background:none;border:0;margin:6px 0}
footer summary{padding:4px 0}
footer details section{padding:0}
footer code{font-size:11px;word-break:break-all}
@media(max-width:930px){.layout{grid-template-columns:1fr}.controls{gap:8px}main{width:min(730px,97vw)}.card{padding:17px}.data td:nth-child(2){width:45%}}
@media(max-width:600px){main{padding:13px 6px 22px}header{gap:4px}header p{display:none}nav{gap:3px;border-bottom:0;font-size:13px}nav button{padding:6px 7px;border-radius:6px;border:1px solid var(--edge)}nav button[aria-pressed=true]{background:var(--light)}.card{padding:13px}.chips{gap:2px}.chips button{font-size:12px;padding:4px 7px}.choice{gap:5px}.controls{padding:11px 0}h2{font-size:18px}.legend{gap:7px 13px;font-size:12px}th,td{font-size:12px;padding:7px 3px}.data td:nth-child(2){width:32%}.result{padding:10px;font-size:13px}.layout{gap:10px}.plot text{font-size:14px}.actions{gap:6px}}
@media print{body{background:white}main{width:100%}.card,details{break-inside:avoid}nav button[aria-pressed=false],footer details{display:none}.layout{grid-template-columns:1.35fr 1fr}.chips button[aria-pressed=true]{outline:1px solid var(--green);color:var(--green)}}
</style>
</head>
<body>
<main>
<header><div class="brand"><svg width="26" height="22" viewBox="0 0 26 22" aria-hidden="true"><path d="M1 6 13 1 25 6 13 11Z" fill="#087567"/><path d="m1 11 12 5 12-5M1 16l12 5 12-5" fill="none" stroke="#087567" stroke-width="2"/></svg> ODS · NLP COURSE</div><p>Синтетические потоки · 2 головы × 16 координат</p></header>
<h1>Как память справляется с длинной историей</h1>
<nav id="tabs" aria-label="Разделы эксперимента"></nav>
<div class="controls" id="controls"></div>
<div id="stage"></div>
<noscript>Для переключения режимов нужен JavaScript. Все данные встроены в файл.</noscript>
<footer>
<p>Проверяем память на числовых ключах. Время поиска текстов и генерации ответов в эксперимент не входит.</p>
<details><summary>Источники и проверка данных</summary><section id="files"></section></details>
</footer>
</main>
<script type="application/json" id="payload">{{DATA}}</script>
<script>
"use strict";
const D = JSON.parse(document.querySelector("#payload").textContent);
const names = {gdn2:"GDN-2",gdn:"GDN",gdn_mlp:"GDN с MLP",delta:"Дельта-правило",attention:"Внимание",fresh:"С актуализацией",ring8:"Окно 8",kv:"Буфер KV"};
const C = {gdn2:"#00786b",gdn:"#415ca4",gdn_mlp:"#7660aa",delta:"#746b56",attention:"#c55e24",fresh:"#405361",ring8:"#748997",kv:"#c55e24"};
const tabs = {quality:"Поиск по ключу",speed:"Время и память",temperature:"Масштаб логитов",banks:"Банки памяти",compact:"Компактный KV",scan:"Ядро Triton"};
const modes = {unique:"Уникальные ключи",overwrite:"Перезапись 16 ключей"};
const state = {tab:"quality", mode:"unique", noise:"exact", length:64, perfLength:1024, tempLength:64, scanLength:1024, scanBatch:1, scanStage:"total", bank:16, measure:"write", compare:"attention"};
const methodKeys=["gdn2","gdn","gdn_mlp","delta","attention","fresh","ring8"];
const range=D.lengths;
const B=[1,4,16,64];
const el=id=>document.getElementById(id);
const fmt=(n,d=2)=>n==null?"—":n.toLocaleString("ru-RU",{minimumFractionDigits:d,maximumFractionDigits:d}).replace(/^-/, "−");
const pct=n=>n==null?"—":fmt(100*n)+"%";
const pp=n=>(n>0?"+":"")+fmt(100*n);
const interval=a=>"от "+fmt(100*a[0])+" до "+fmt(100*a[1])+" п. п.";
const dot=k=>'<i class="swatch" style="--c:'+C[k]+'"></i>';
const name=k=>'<span class="method">'+dot(k)+names[k]+'</span>';
const tr=(a,highlight=false)=>'<tr'+(highlight?' class="accent"':'')+'>'+a.map(x=>'<td>'+x+'</td>').join("")+'</tr>';
const table=(cols,rows,cls="")=>'<div class="scroll"><table class="'+cls+'"><thead><tr>'+cols.map(c=>'<th scope="col">'+c+'</th>').join("")+'</tr></thead><tbody>'+rows+'</tbody></table></div>';
const chips=(key,opts)=>Object.entries(opts).map(([v,label])=>'<button data-k="'+key+'" data-v="'+v+'" aria-pressed="'+(String(state[key])===v)+'">'+label+'</button>').join("");
const group=(key,opts,label="")=>'<div class="choice">'+(label?'<span>'+label+'</span>':'')+'<div role="group" aria-label="'+(label||(key==="measure"?"Показатель":"Режим потока"))+'" class="chips">'+chips(key,opts)+'</div></div>';
const nums=(key,list,label)=>group(key,Object.fromEntries(list.map(n=>[n,fmt(n,0)])),label);
const legend=lines=>'<div class="legend">'+lines.map(l=>'<span><i style="--c:'+l.color+';border-top-style:'+(l.dash?"dashed":"solid")+'"></i>'+l.label+'</span>').join("")+'</div>';
const track=(n,color)=>'<div aria-hidden="true" class="track"><i style="width:'+100*n+'%;--c:'+color+'"></i></div>';
const rank=(keys,get)=>table(["Механизм","","Точность"],keys.map(k=>tr([name(k),track(get(k),C[k]),pct(get(k))],k==="gdn2")).join(""),"data");
const box=s=>'<div class="result">'+s+'</div>';
const note=s=>'<p class="note">'+s+'</p>';
const heading=(label,title,sub="")=>'<div class="kicker">'+label+'</div><h2>'+title+'</h2>'+(sub?'<p class="sub">'+sub+'</p>':"");
const card=s=>'<article class="card">'+s+'</article>';
const layout=(a,b)=>'<div class="layout">'+card(a)+card(b)+'</div>';
const details=(label,content)=>'<details><summary>'+label+'</summary><section>'+content+'</section></details>';
const series=(k,points,dash=false,label=names[k])=>({points,color:C[k],label,dash});
const normalTicks=[0,25,50,75,100];

function plot(lines,labels,key,ticks,caption){
 const W=innerWidth<600?410:663,H=297;
 const left=56,right=W-34,top=18,bottom=H-57;
 const low=ticks[0],high=ticks[ticks.length-1],step=(right-left)/(labels.length-1);
 const x=i=>left+step*i,y=v=>bottom-(v-low)/(high-low)*(bottom-top);
 let svg='<svg class="plot" viewBox="0 0 '+W+' '+H+'" role="img" aria-label="'+caption+'">';
 const line=(x1,y1,x2,y2,c,d="")=>'<line x1="'+x1+'" x2="'+x2+'" y1="'+y1+'" y2="'+y2+'" stroke="'+c+'" '+d+'/>';
 const sel=labels.indexOf(Number(state[key]));
 svg+='<rect x="'+(x(sel)-15)+'" y="'+(top-6)+'" rx="8" width="30" height="'+(bottom-top+12)+'" fill="#e1f3ea"/>';
 for (let t of ticks) {
   svg+=line(left,y(t),right,y(t),t===0?"#96a8b1":"#dce5e7");
   svg+='<text x="'+(left-11)+'" y="'+(y(t)+5)+'" text-anchor="end">'+fmt(t,Number.isInteger(t)?0:2)+'</text>';
 }
 labels.forEach((v,i)=>{
   svg+='<text x="'+x(i)+'" y="'+(bottom+26)+'" text-anchor="middle" '+(i===sel?'style="font-weight:700;fill:#00695d"':'')+'>'+fmt(v,0)+'</text>';
 });
 svg+='<text x="'+((left+right)/2)+'" y="'+(H-4)+'" text-anchor="middle">'+(key==="bank"?"Число банков на голову":"Число записей")+'</text>';
 for(const s of lines.filter(l=>l.ci)){
   const upper=s.ci.map((v,i)=>x(i)+","+y(100*v[1]));
   const lower=s.ci.map((v,i)=>x(i)+","+y(100*v[0])).reverse();
   svg+='<polygon points="'+upper.concat(lower).join(" ")+'" fill="'+s.color+'" opacity=".15"/>';
 }
 for(const s of lines){
   const pts=s.points.map((v,i)=>x(i)+","+y(v)).join(" ");
   svg+='<polyline fill="none" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round" stroke="'+s.color+'" points="'+pts+'" '+(s.dash?'stroke-dasharray="6 6"':'')+'/>';
   s.points.forEach((v,i)=>svg+='<circle cx="'+x(i)+'" cy="'+y(v)+'" r="'+(i===sel?5.4:3.6)+'" fill="'+s.color+'" stroke="#fff" stroke-width="1.1"/>');
 }
 labels.forEach((v,i)=>{
   const a=Math.max(0,x(i)-step/2),b=Math.min(W,x(i)+step/2);
   svg+='<rect class="pick" data-k="'+key+'" data-v="'+v+'" x="'+a+'" y="0" width="'+(b-a)+'" height="'+H+'"><title>'+fmt(v,0)+' · '+lines.map(s=>s.label+' '+fmt(s.points[i])).join(' / ')+'</title></rect>';
 });
 return legend(lines)+svg+'</svg>';
}

function quality(){
 const a=D.accuracy[state.mode],r=a[range.indexOf(state.length)];
 const keys=state.mode==="unique"?["attention","gdn","gdn2","ring8"]:["fresh","attention","gdn","gdn2","ring8"];
 const lines=keys.map(k=>series(k,a.map(v=>v[k].accuracy*100),k==="ring8"));
 const gap=r.gdn2_minus_gdn;
 const left=heading("Основная серия · "+D.streams+" потоков","Доля верных ответов, %","После заполнения памяти задаём "+D.queries+" запросов с точными ключами.")+
    plot(lines,range,"length",normalTicks,"Точность по длине истории")+
    note(state.mode==="unique"?"По одному запросу из каждого из 16 интервалов истории. У обеих версий внимания точность одинакова.":"Запросы к последним значениям всех 16 ключей. При 16 записях повторов ещё нет.");
 const right=heading("Выбранная длина · "+fmt(state.length,0),"Точность по методам")+
    rank(methodKeys,k=>r[k].accuracy)+
    box('<p>GDN-2 минус GDN <b>'+pp(gap.delta)+' п. п.</b></p><p>95% ДИ '+interval(gap.ci95)+'</p>')+
    note("Случайный выбор даёт 6,25%. У обученных моделей усреднены три запуска.");
 const extra=table(["Возраст записи","Запросы","GDN-2","GDN","Внимание","С актуализацией"],r.age_count.map((n,j)=>n?tr([D.age[j]+"–"+(D.age[j+1]-1),fmt(n,0),...["gdn2","gdn","attention","fresh"].map(k=>pct(r[k].by_age[j]))]):"").join(""));
 return layout(left,right)+details("Точность по давности последней записи",note("Возраст равен числу последующих записей. В таблице показаны только группы, для которых есть запросы.")+extra+
   (r.changed_count?note("Только обновления со сменой класса ("+fmt(r.changed_count,0)+" запросов). GDN-2 воспроизвела "+pct(r.gdn2.changed)+", GDN — "+pct(r.gdn.changed)+"."):""))+
   details("Что сравнивают модели",note("У GDN стирание и запись связаны. У GDN-2 они разделены по координатам. В GDN с MLP добавлен скрытый слой, чтобы сравнять число параметров. Дельта-правило использует единичные коэффициенты.")+
   note("Обычное внимание смешивает значения повторных записей одного ключа. Вариант с актуализацией скрывает прежние точные совпадения. Окно 8 проверяет актуальность в последних восьми парах.")+
   note("Обучение на 32 записях. Уникальные ключи и повторные обновления проверены отдельно. Доверительный интервал рассчитан по целым потокам, 2 000 выборок, без повторного обучения."));
}

const speedTitles={write:["Запись","мс"],read:["Чтение","мкс"],state:["Состояние","КиБ"],wps:["Пар в секунду","пар/с"],qps:["Запросов в секунду","запр./с"]};
function speed(){
 const m=state.measure,v=state.compare,sz=m==="state",rate=m==="wps"||m==="qps",isRead=m==="read"||m==="qps";
 const i=range.indexOf(state.perfLength);
 const data=D.bench;
 const cp=data.cpu[state.mode][i], gpu=data.cuda[state.mode][i];
 const format=x=>fmt(x,sz||rate?0:m==="read"?2:3);
 const headline=sz?"Постоянное состояние, КиБ":rate?(isRead?"Чтение, тыс. запросов/с":"Запись, тыс. пар/с"):isRead?"Чтение 16 запросов, мкс":"Запись всей истории, мс";
 const picker='<label class="choice">Второй метод <select id="comparison">'+methodKeys.filter(k=>k!=="gdn2").map(k=>'<option value="'+k+'" '+(k===v?"selected":"")+'>'+names[k]+'</option>').join("")+'</select></label>';
 const lines=[];
 for(const d of sz?["cpu"]:["cpu","cuda"]){
   for(const k of ["gdn2",v]){
     lines.push(series(k,data[d][state.mode].map(row=>row[k][m]/(rate?1000:1)),d==="cpu"&&!sz,names[k]+(sz?"":d==="cpu"?" · CPU":" · T4")));
   }
 }
 const max=Math.max(...lines.flatMap(l=>l.points));
 let unit=max/4;
 const base=10**Math.floor(Math.log10(unit));
 unit=base*[1,1.25,1.5,2,2.5,3,4,5,6,8,10].find(f=>base*f>=unit);
 const ticks=sz?(max===2?[0,0.5,1,1.5,2]:[0,64,128,192,256]):[0,1,2,3,4].map(t=>Number((t*unit).toPrecision(6)));
 const left='<div class="linehead"><div>'+heading("Измерения PyTorch · FP32",headline)+'</div>'+picker+'</div>'+
    plot(lines,range,"perfLength",ticks,headline+" по длине истории")+
    note(sz?"Показаны только хранилища тензоров. Кривые CPU и T4 совпадают. У всех матричных методов и окна 8 одинаковый объём состояния.":"Пунктир — Apple M5 Pro, два потока CPU. Сплошная линия — Tesla T4. Один поток данных, два прогрева и семь измерений.");
 const ratio=(num,den)=>fmt(Math.max(num,den)/Math.min(num,den),2)+" раза";
 const phrase=(data)=>{
    const a=data.gdn2[m], b=data[v][m];
    if(a===b)return "одинаково";
    if(Math.abs(a/b-1)<0.005)return "разница менее 0,5%";
    return (rate?a>b:a<b)?"быстрее в "+ratio(a,b):"медленнее в "+ratio(a,b);
 };
 const compare=sz?(gpu[v].state===gpu.gdn2.state?"У обеих моделей одинаковый объём состояния.":'Состояние GDN-2 занимает в <b>'+fmt(gpu[v].state/gpu.gdn2.state,0)+'</b> раз меньше места, чем полный буфер KV.'):
   '<p>GDN-2 по сравнению с методом «'+names[v]+'»</p><p>T4 — <b>'+phrase(gpu)+'</b>. CPU — <b>'+phrase(cp)+'</b>.</p>';
 const columns=sz?["Механизм","Состояние","Пик записи¹","Пик чтения¹"]:["Механизм","CPU","T4"];
 const rows=methodKeys.map(k=>tr(sz?[name(k),format(gpu[k].state),fmt(gpu[k].peakW,1),fmt(gpu[k].peakR,1)]:[name(k),format(cp[k][m]),format(gpu[k][m])],k==="gdn2")).join("");
 const right=heading("Число записей · "+fmt(state.perfLength,0),rate?speedTitles[m][0]:speedTitles[m][0]+", "+speedTitles[m][1])+
    table(columns,rows)+box(compare)+note(sz?"¹ Дополнительные пиковые аллокации PyTorch на T4, КиБ. В них не входит заранее выделенный кэш.":rate?"Большее значение означает более высокую пропускную способность.":"Меньшее время означает более быструю операцию.");
 return layout(left,right)+details("Протокол измерения и единицы",note("PyTorch eager, один поток данных, два прогрева, семь повторов в перемешанном порядке. Время синхронизировано с GPU, включает вызовы из Python. CPU и GPU проверены раздельно.")+
   note("Запись в память включает расчёт коэффициентов для каждой пары. У внимания готовые ключи и значения копируются в заранее выделенный буфер. Читаем один пакет из 16 запросов после заполнения истории. Производительность равна количеству пар или запросов, делённому на медиану времени соответствующего блока.")+
   note("Состояние не включает параметры и рабочие буферы. Пик измеряет дополнительное выделение памяти PyTorch на операции. Расход всей видеопамяти и ускорение RAG здесь не измерялись."));
}

function temperature(){
 const a=D.temperature[state.mode],r=a[range.indexOf(state.tempLength)];
 const lines=[series("attention",a.map(v=>100*v.fixed_gap.delta),false,"Множитель 8"),series("gdn2",a.map(v=>100*v.scaled_gap.delta),false,"Обучаемый множитель")];
 lines[0].ci=a.map(v=>v.fixed_gap.ci95);
 lines[1].ci=a.map(v=>v.scaled_gap.ci95);
 const ticks=state.mode==="unique"?[-5,0,10,20,30]:[-10,-7.5,-5,-2.5,0,2.5,5];
 const left=heading("Новые потоки · контроль температуры","Разница между GDN-2 и GDN, п. п.","Выше нуля точнее GDN-2, ниже нуля — GDN.")+
    plot(lines,range,"tempLength",ticks,"Разность точностей двух моделей")+
    note("Обе модели обучали с начальным множителем 8 перед softmax. Цветные полосы показывают 95%-е доверительные интервалы по потокам.");
 const right=heading("Число записей · "+fmt(state.tempLength,0),"Доля верных ответов")+
    table(["Модель","Фиксированный","Обучаемый"],["gdn2","gdn"].map(k=>tr([names[k],pct(r[k].accuracy),pct(r[k+"_scaled"].accuracy)])).join("")+
      tr(["Разница, п. п.",pp(r.fixed_gap.delta),pp(r.scaled_gap.delta)],true))+
    box('<p>Изменение разницы <b>'+pp(r.change.delta)+' п. п.</b></p><p>95% ДИ '+interval(r.change.ci95)+'</p>')+
    note("Для обучаемого множителя 95% ДИ разницы между моделями "+interval(r.scaled_gap.ci95))+
    note("Новые потоки сгенерированы отдельно. Для парного сравнения используйте только результаты этой серии.");
 return layout(left,right)+details("Почему масштаб важен при обучении",note("Положительный множитель не меняет порядок итоговых оценок. Он меняет функцию потерь и тем самым влияет на выученные веса. У GDN один коэффициент определяет силу стирания и записи. Дополнительный множитель даёт возможность менять масштаб логитов независимо от стирания.")+
    table(["Итоговый множитель","Запуск 42","Запуск 43","Запуск 44"],["gdn","gdn2"].map(k=>tr([names[k],...D.scales[k].map(x=>fmt(x))])).join(""))+
    note("По 128 потоков на длину и режим, 16 запросов на поток. Интервалы рассчитаны парным бутстрэпом по потокам с 2 000 повторов и описывают только неопределённость тестовых данных."));
}

function banks(){
 const tag=state.mode+"_"+state.noise;
 const a=D.banks[tag],p=a.accuracy,sel=state.bank;
 const by=k=>p[k+"_"+sel];
 const keys=["gdn2","gdn","delta","kv","fresh"];
 const lines=(state.mode==="unique"||state.noise==="noisy"?["gdn2","gdn","delta","kv"]:keys).map(k=>
   series(k,B.map(b=>100*p[k+"_"+b]),k==="delta"));
 const b=D.bankScale[tag],gap=a.gdn2_16_minus.gdn2_1;
 const left=heading("Диагностическая серия · 1 024 записи","Точность по числу банков, %","Объём состояния пропорционален числу банков. Веса заморожены.")+
    plot(lines,B,"bank",normalTicks,"Точность для разного числа банков")+
    note("В каждой голове "+(sel===1?"один банк":sel===4?"четыре банка":fmt(sel,0)+" банков")+". При том же объёме памяти буфер хранит последние "+fmt(8*sel,0)+" пар KV. Потоки отличаются от основной серии.");
 const right=heading("Одинаковый объём · "+fmt(sel*2,0)+" КиБ","Результаты при выбранном бюджете")+
    rank(keys,by)+
    box("Доля совпавших адресов при записи и чтении <b>"+pct(a.same_address_fraction[sel])+"</b>.")+
    note("Учитываем обе головы отдельно. При шуме часть запросов попадает в другой банк. В контроле с актуализацией маскируются старые точные совпадения.")+
    note("Полный KV-кэш, 256 КиБ. Внимание — "+pct(p.kv_128)+", с актуализацией — "+pct(p.fresh_128)+".");
 return layout(left,right)+details("Как вычисляется адрес и что меняет масштаб при 16 банках",note("Номер банка задают знаки первых координат другой головы ключа. Каждая голова обращается к одному банку. Остальные банки не затухают. Проверяем 128 потоков по 16 запросов. В режиме с шумом добавляем к ключу независимый гауссов шум с σ = 0,10 и повторно нормируем.")+
    note("GDN-2 при 16 банках минус GDN-2 с одним банком даёт "+pp(gap.delta)+" п. п. (95% ДИ "+interval(gap.ci95)+"). Для интервала брали 5 000 бутстрэп-выборок по потокам.")+
    table(["При 16 банках","Множитель 8","Обучаемый множитель"],["gdn2","gdn"].map(k=>tr([names[k],pct(b[k]),pct(b[k+"_learned"])] )).join(""))+
    note("Дополнительная проверка использует те же потоки, что и опыт с банками. Обучаемый множитель менял функцию потерь при обучении, веса перенесены без дообучения."));
}

function compact(){
 const r=D.compact[state.mode];
 const labels=["Ключ FP32 · 128 пар","4 бита на координату · 1 024 пары","Ключ FP32 · 1 024 пары"];
 const a=[r.fp32_128,r,r.fp32_1024];
 const symbols=["gdn","gdn2","fresh"];
 const fmtKiB=x=>fmt(x.state_bytes/1024,Number.isInteger(x.state_bytes/1024)?0:3);
 const left=heading("Потоки из опыта с банками · 1 024 записи","Как хранить ключ и номер класса","Объём постоянного хранилища, КиБ. У всех вариантов один байт на метку.")+
   a.map((v,i)=>'<div class="box"><div class="pair"><b>'+labels[i]+'</b><strong>'+fmtKiB(v)+' КиБ</strong></div>'+track(v.state_bytes/a[2].state_bytes,C[symbols[i]])+'</div>').join("")+
   note("Сжатый ключ занимает 16 байт. Вместе с меткой получается 17 байт на пару. Память и время на распаковку не измеряли.");
 const right=heading("Дополнительный контроль","Доля верных ответов")+
    table(["Формат","Точный ключ","С шумом"],a.map((v,i)=>tr([labels[i],pct(v.exact),pct(v.noisy)],i===1)).join(""))+
    '<div class="box"><div class="big">'+fmt(a[2].state_bytes/r.state_bytes,2)+'×</div><p>Во столько раз уменьшился объём хранения 1 024 пар по сравнению с ключом FP32 и однобайтовым классом.</p></div>'+
    note("Один из 16 классов можно закодировать одним байтом. На произвольные векторы значений этот вывод не переносится.");
 return layout(left,right)+details("Как устроен контроль",note("В каждом потоке по 1 024 присваивания. Используем те же 128 потоков и 16 запросов на поток, что и при проверке банков. Из 32 координат ключа каждая округляется после умножения на 7 и хранится в четырёх битах. При чтении ключи распаковываются и нормируются по головам.")+
    note("Выбираем запись с максимальным средним косинусом. При равенстве побеждает последняя. Здесь сравниваем явные пары ключа и метки по этому правилу. Буферы на вкладке «Банки памяти» хранят значения как векторы FP32 и применяют softmax."));
}

function scan(){
 const data=D.scan,env=data.environment;
 const sequence=data.rows[state.mode][state.scanBatch];
 const r=sequence[data.lengths.indexOf(state.scanLength)], v=r.median_us;
 const main=state.scanStage==="total", phase=state.scanStage;
 const lines=[series("gdn2",sequence.map(q=>q.total_speedup),!main,"Prefill и чтение"),
              series("gdn",sequence.map(q=>q.scan_speedup),main,"Только scan")];
 const left=heading("Tesla T4 · CUDA Events · FP32","Ускорение GDN-2 при переходе на Triton, ×",
    "Сравниваем с циклом PyTorch на тех же входах. Вся последовательность известна заранее.")+
   plot(lines,data.lengths,"scanLength",[0,50,100,150,200],"Парное ускорение относительно PyTorch")+
   note("Каждая точка — медиана 15 парных отношений времени PyTorch к Triton. Отношение двух медиан может дать другой результат.")+
   box("<b>Ускорение относится только к памяти GDN-2.</b> Скорость RAG здесь не измеряли. Эмбеддинги, выбор документов и генерация ответа в опыт не входят.");
 const perf=(id,label)=>tr([label,fmt(v[id]),fmt(r.peak_extra_bytes[id]/1024,1)],id==="triton_"+phase);
 const right=heading("На пакет · "+fmt(state.scanBatch,0)+" × "+fmt(state.scanLength,0)+" записей",main?"Полный проход памяти":"Рекурсия с готовыми коэффициентами")+
    '<div class="pair"><span class="big">'+fmt(r[phase+"_speedup"])+'×</span><span class="dim">Triton быстрее в '+r[phase+"_wins"]+' из '+data.repetitions+' пар</span></div>'+
    table(["Операция","Медиана, мкс","Доп. пик, КиБ"],perf("torch_"+phase,"GDN-2 · PyTorch")+perf("triton_"+phase,"GDN-2 · Triton")+perf("attention","Внимание · чтение"))+
    note(main?"Оба прохода включают расчёт коэффициентов, рекурсию и чтение 16 запросов на поток.":"Сравниваем только обновление матриц за весь префикс. Подготовка коэффициентов и чтение исключены.")+
    note("Внимание читает готовые ключи и значения без копирования. Оно выполняет другую операцию и не участвует в расчёте ускорения.")+
    box("На проверочных входах верных ответов у GDN-2 <b>"+r.check.correct[0]+" из "+r.check.queries+"</b>, у внимания <b>"+r.check.correct[2]+" из "+r.check.queries+"</b>. После замены ядра все ответы GDN-2 сохранились.");
 const stages=perf("gate","Коэффициенты")+perf("torch_scan","Scan · PyTorch")+perf("triton_scan","Scan · Triton")+perf("read","Чтение GDN-2")+perf("torch_total","Весь проход · PyTorch")+perf("triton_total","Весь проход · Triton")+perf("attention","Чтение внимания");
 return layout(left,right)+details("Все операции, точность вычислений и границы сравнения",
    table(["Операция","Медиана, мкс","Доп. пик, КиБ"],stages)+
    note("Максимальная абсолютная разница после замены ядра для матриц — "+r.check.state_max.toExponential(2).replace(".",",")+", для логитов — "+r.check.logits_max.toExponential(2).replace(".",",")+". Число верных ответов относится только к входам замера. Оценка по 128 потокам приведена отдельно на вкладке «Поиск по ключу».")+
    note("PyTorch "+env.torch+", CUDA "+env.cuda+", Triton "+env.triton+". После трёх прогревов методы чередовали в случайном порядке. Время операций измеряли отдельно, складывать медианы нельзя. Дополнительный пик учитывает тензоры PyTorch сверх объёма, занятого перед началом операции.")+
    note("На вкладке «Время и память» коэффициенты вычисляются пошагово. Здесь их вычисляют пакетом. При последовательном выборе источников следующий документ зависит от предыдущего решения, поэтому сразу обработать весь префикс таким способом нельзя."));
}
const parts={quality,speed,temperature,banks,compact,scan};
const initialTab=location.hash.slice(1);
if(Object.hasOwn(parts,initialTab))state.tab=initialTab;
function render(){
 const t=state.tab;
 el("tabs").innerHTML=chips("tab",tabs);
 const mode=group("mode",modes);
 const metric=t==="speed"?group("measure",{write:"Запись",read:"Чтение",state:"Память",wps:"Пар/с",qps:"Запросов/с"}):"";
 const noise=t==="banks"?group("noise",{exact:"Точный",noisy:"С шумом"},"Запрос"):"";
 const scanControls=t==="scan"?nums("scanBatch",D.scan.batches,"Потоков")+group("scanStage",{total:"Prefill и чтение",scan:"Только scan"},"Этап"):"";
 const top=t==="scan"?nums("scanLength",D.scan.lengths,"Записей"):t==="banks"?nums("bank",B,"Банков"):t==="compact"?"":nums(t==="quality"?"length":t==="speed"?"perfLength":"tempLength",range,"Записей");
 el("controls").innerHTML=mode+metric+noise+scanControls+top;
 el("stage").innerHTML=parts[t]();
}
el("files").innerHTML='<p>Встроенные данные и их контрольные суммы SHA-256. Все пути указаны относительно experiments/cycle2.</p>'+Object.entries(D.sources).map(([k,v])=>'<p><b>'+k+'</b> · <code>'+v+'</code></p>').join("");
document.addEventListener("click",ev=>{
 const b=ev.target.closest("[data-k]");
 if(!b)return;
 const key=b.dataset.k,value=b.dataset.v;
 state[key]=typeof state[key]==="number"?Number(value):value;
 const keyed=ev.detail===0;
 render();
 if(keyed){
    const target=document.querySelector('button[data-k="'+key+'"][data-v="'+value+'"]');
    if(target)target.focus({preventScroll:true});
 }
});
document.addEventListener("change",ev=>{
 if(ev.target.id==="comparison"){
    state.compare=ev.target.value;
    render();
    el("comparison").focus({preventScroll:true});
 }
});
window.matchMedia("(max-width:599px)").addEventListener("change",render);
render();
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--out", type=Path, default=HERE / "dashboard.html")
    args = parser.parse_args()
    page = render()
    if args.verify:
        if page != args.out.read_text():
            raise ValueError(f"{args.out} is stale")
        print("Dashboard reproduces from nine archived inputs.")
    else:
        args.out.write_text(page)
        print(args.out)


if __name__ == "__main__":
    main()
