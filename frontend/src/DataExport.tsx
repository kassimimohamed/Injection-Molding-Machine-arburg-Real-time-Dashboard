import {useEffect,useMemo,useState} from "react";
import {Database,Download,Eye,Search} from "lucide-react";
import {downloadDataExport,fetchDataExportFields,previewDataExport} from "./api";
import type {DataExportField,DataExportPreview,DataExportRequest,DataExportSource} from "./api";
import type {Machine} from "./types";

const localDateTime=(date:Date)=>{const shifted=new Date(date.getTime()-date.getTimezoneOffset()*60000);return shifted.toISOString().slice(0,16)};
const defaults=()=>{const end=new Date();const start=new Date(end.getTime()-24*60*60*1000);return {start:localDateTime(start),end:localDateTime(end)}};
const preferredCycleFields=["machine_cycle","cycle_start","cycle_duration_s","heater_zone_5_setpoint_degc","cooling_setpoint_degc","data_quality_status","anomaly_score","anomaly_threshold","detector_status"];

export function DataExport({machine}:{machine:Machine}){
 const initial=defaults();
 const [source,setSource]=useState<DataExportSource>("influx_raw"),[fields,setFields]=useState<DataExportField[]>([]),[selected,setSelected]=useState<string[]>([]);
 const [start,setStart]=useState(initial.start),[end,setEnd]=useState(initial.end),[search,setSearch]=useState(""),[preview,setPreview]=useState<DataExportPreview|null>(null);
 const [busy,setBusy]=useState(false),[error,setError]=useState("");
 useEffect(()=>{setBusy(true);setError("");setPreview(null);fetchDataExportFields(source).then(result=>{setFields(result.fields);const available=new Set(result.fields.map(x=>x.name));const preferred=source==="postgres_cycles"?preferredCycleFields.filter(x=>available.has(x)):result.fields.slice(0,10).map(x=>x.name);setSelected(preferred)}).catch(e=>setError(e instanceof Error?e.message:"Parameter konnten nicht geladen werden.")).finally(()=>setBusy(false))},[source,machine.machine_id]);
 const visible=useMemo(()=>fields.filter(field=>field.name.toLowerCase().includes(search.toLowerCase())),[fields,search]);
 const grouped=useMemo(()=>Object.entries(visible.reduce<Record<string,DataExportField[]>>((all,field)=>{(all[field.group]??=[]).push(field);return all},{})),[visible]);
 const request=(format:"csv"|"xlsx"):DataExportRequest=>({machine_id:machine.machine_id,source,start:new Date(start).toISOString(),end:new Date(end).toISOString(),fields:selected,format,preview_limit:20});
 const validate=()=>{if(!start||!end)throw new Error("Bitte Beginn und Ende auswählen.");if(new Date(end)<=new Date(start))throw new Error("Das Ende muss nach dem Beginn liegen.");if(!selected.length)throw new Error("Bitte mindestens einen Parameter auswählen.")};
 const showPreview=async()=>{setBusy(true);setError("");try{validate();setPreview(await previewDataExport(request("csv")))}catch(e){setError(e instanceof Error?e.message:"Vorschau fehlgeschlagen.")}finally{setBusy(false)}};
 const download=async()=>{setBusy(true);setError("");try{validate();await downloadDataExport(request(source==="influx_raw"?"csv":"xlsx"))}catch(e){setError(e instanceof Error?e.message:"Export fehlgeschlagen.")}finally{setBusy(false)}};
 const toggle=(name:string)=>setSelected(current=>current.includes(name)?current.filter(x=>x!==name):[...current,name]);
 return <section className="export-page">
  <header className="export-header"><div><span className="eyebrow">Datenbereitstellung</span><h2>Datenexport</h2><p>Rohsignale aus InfluxDB oder zusammengefasste Zyklusdaten aus PostgreSQL auswählen und herunterladen.</p></div><Database size={30}/></header>
  <div className="export-source" role="group" aria-label="Datenquelle"><button className={source==="influx_raw"?"active":""} onClick={()=>setSource("influx_raw")}><strong>InfluxDB-Rohdaten</strong><span>Zeitaufgelöste Maschinenwerte</span></button><button className={source==="postgres_cycles"?"active":""} onClick={()=>setSource("postgres_cycles")}><strong>PostgreSQL-Zyklusdaten</strong><span>Eine Zeile pro abgeschlossenem Zyklus</span></button></div>
  <section className="export-panel"><div className="export-period"><label>Beginn<input type="datetime-local" value={start} onChange={e=>{setStart(e.target.value);setPreview(null)}}/></label><label>Ende<input type="datetime-local" value={end} onChange={e=>{setEnd(e.target.value);setPreview(null)}}/></label></div>
   <div className="export-fields-head"><div><h3>Parameter</h3><p>{selected.length} von {fields.length} ausgewählt</p></div><div className="export-field-actions"><button onClick={()=>setSelected(fields.map(x=>x.name))}>Alle auswählen</button><button onClick={()=>setSelected([])}>Auswahl löschen</button></div></div>
   <label className="export-search"><Search size={17}/><input placeholder="Parameter suchen" value={search} onChange={e=>setSearch(e.target.value)}/></label>
   <div className="export-field-list">{busy&&!fields.length?<p>Lade Parameter...</p>:grouped.map(([group,items])=><section key={group}><h4>{group}</h4><div>{items.map(field=><label key={field.name}><input type="checkbox" checked={selected.includes(field.name)} onChange={()=>toggle(field.name)}/><span>{field.name}</span></label>)}</div></section>)}</div>
   {error&&<div className="error-strip">{error}</div>}
   <div className="export-actions"><button onClick={()=>void showPreview()} disabled={busy}><Eye size={17}/>Vorschau anzeigen</button><button className="primary" onClick={()=>void download()} disabled={busy}><Download size={17}/>{source==="influx_raw"?"CSV herunterladen":"XLSX herunterladen"}</button></div>
  </section>
  {preview&&<section className="export-preview"><header><h3>Vorschau</h3><span>{preview.has_more?`Erste ${preview.row_count} passende Zeilen`:`${preview.row_count.toLocaleString("de-DE")} gefundene Zeilen`}</span></header><div className="table-scroll"><table><thead><tr>{preview.columns.map(column=><th key={column}>{column}</th>)}</tr></thead><tbody>{preview.rows.map((row,index)=><tr key={index}>{preview.columns.map(column=><td key={column}>{row[column]==null?"--":String(row[column])}</td>)}</tr>)}</tbody></table></div></section>}
 </section>
}
