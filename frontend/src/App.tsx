import { useEffect, useMemo, useState, type ReactNode } from 'react'
import { api, apiDownload, backendMode, uploadFile, type BackendMode } from './api/client'
import { beginLogin, completeLoginFromUrl, isAuthenticated, logout, oidcConfigured } from './api/auth'

type Page = 'sources'|'audit'|'jobs'|'eeg'|'map'|'comparison'|'uncertainty'|'external'|'consensus'|'review'|'exports'
type Dataset = {id:string; name:string; status:string; source_type:string}
type DataSource = {key:string;canonical_name:string;provider:string;provider_dataset_id:string;canonical_url:string;doi?:string|null;version:string;observed_latest_version?:string|null;license:string;intended_role:string;modality:string;expected_annotations:string;expected_coordinates:string;compatibility_class:string;primary_task_compatibility:string;supported_model_profiles:string[];overlap_risk:string;requires_overlap_resolution:boolean;source_notes:string[];registry_status:string;source_drift_note?:string|null;acquisition?:{id:string;state:string;dataset_id:string;bytes_total?:number|null;files_total?:number|null;dataset_fingerprint?:string|null;error_code?:string|null}|null}
type OverlapRecord = {source:string;target:string;status:string;evidence:Record<string,unknown>}
type StudyRun = {id:string;state:string;source_dataset_key?:string|null;target_dataset_key?:string|null;result?:Record<string,unknown>;job_id?:string|null}
type Job = {id:string; type:string; state:string; progress:number; stage?:string; result?:Record<string,unknown>; error?:{code?:string; message?:string}|null}
type Patient = {id:string;research_id:string}
type Seizure = {id:string;research_id:string;seizure_type:string;sampling_frequency_hz?:number;onset_s?:number;spread_s?:number}
type Electrode = {id:string;name:string;x_mm?:number|null;y_mm?:number|null;z_mm?:number|null}
type Model = {id:string;name:string;target:string;algorithm:string;validated:boolean}
type PredictionRow = {patient_id:string;seizure_id:string;seizure_type?:string;electrode_id:string;onset_consensus_probability?:number;spread_consensus_probability?:number;onset_expert_vote_proportion?:number;spread_expert_vote_proportion?:number;individual_expert_labels?:Record<string,boolean|null>;predicted_clinical_ambiguity:number;epistemic_uncertainty:number;ood_score:number;ood?:boolean;signal_quality:number|null;methodological_instability:number|null;abstained:boolean;abstention_reasons:string[];observed_clinical_ambiguity?:number}
type Prediction = {id:string;model_id:string;dataset_id:string;abstained:boolean;abstention_reasons:string[];output:{target:string;rows:PredictionRow[]}}
type Waveform = {channels:string[];times_s:number[];samples:number[][];sfreq:number;ueo_s:number;analysis_windows:{baseline:number[];onset:number[];early_spread:number[]};montage:string}
type Spectrum = {psd:Array<{channel:string;frequencies_hz:number[];power:number[]}>;spectrogram?:{times_s:number[];frequencies_hz:number[];power:number[][]}|null}
type Mode = BackendMode | 'Synthetic demonstration' | 'Local browser analysis'
type CalibrationPoint = {bin_low:number;bin_high:number;mean_predicted_probability:number;observed_expert_positive_rate:number;expert_decisions:number;contacts:number}
type RiskPoint = {coverage:number;risk:number;n_retained:number}
type Reliability = {prediction_id:string;target:string;calibration_curve:CalibrationPoint[];risk_coverage:Record<string,RiskPoint[]>;patient_performance:Array<{patient_id:string;expert_brier:number;expert_decisions:number;contacts:number}>;model_metrics:Record<string,unknown>;expert_disagreement_association:number|null;ood:{mean_score:number|null;max_score:number|null;flagged_contacts:number};preprocessing_sensitivity:{available:boolean;mean_instability:number|null;max_instability:number|null};abstention:{contacts:number;abstained_contacts:number;reason_counts:Record<string,number>};limitations:string[]}
type CrossConsensus = {contact:string;seizures_observed:number;high_rank_recurrence:number|null;mean_onset_probability:number|null;mean_spread_probability:number|null;onset_variability:number|null;spread_variability:number|null;mean_methodological_instability:number|null;seizure_type_summary:Record<string,{seizures:number;mean_onset_probability:number|null;mean_spread_probability:number|null}>;reviewer_dispositions:Record<string,number>;latest_reviewer_disposition:string|null}
type Review = {id:string;reviewer:string;disposition:string;rationale:string|null;seizure_id:string|null;electrode_id:string|null;created_at:string}
type PreflightAudit = {dataset_id:string;status:string;details:{preflight_automated_passed?:boolean;preflight_patient?:string;preflight_report_sha256?:string;preflight_html_artifact_id?:string;preflight_json_artifact_id?:string;manual_preflight_signed?:boolean;preflight_warnings?:string[];preflight_errors?:string[];preflight_manual_signoff?:Record<string,unknown>}}

const pages: Array<[Page,string]> = [
  ['sources','Dataset Registry'], ['audit','Dataset Audit'], ['jobs','Processing Jobs'], ['eeg','EEG Explorer'], ['map','Electrode Map'],
  ['comparison','Consensus Comparison'], ['uncertainty','Uncertainty & Reliability'], ['external','External Validation'], ['consensus','Cross-Seizure Consensus'],
  ['review','Human Review'], ['exports','Reproducibility & Export']
]

const syntheticRows: PredictionRow[] = [
  {patient_id:'SYN',seizure_id:'SYN-01',electrode_id:'A1-A2',onset_consensus_probability:.82,predicted_clinical_ambiguity:.68,epistemic_uncertainty:.08,ood_score:.12,signal_quality:.94,methodological_instability:.09,abstained:false,abstention_reasons:[],observed_clinical_ambiguity:.92},
  {patient_id:'SYN',seizure_id:'SYN-01',electrode_id:'A2-A3',onset_consensus_probability:.61,predicted_clinical_ambiguity:.96,epistemic_uncertainty:.14,ood_score:.17,signal_quality:.88,methodological_instability:.23,abstained:false,abstention_reasons:[],observed_clinical_ambiguity:.92},
  {patient_id:'SYN',seizure_id:'SYN-01',electrode_id:'B1-B2',onset_consensus_probability:.31,predicted_clinical_ambiguity:.89,epistemic_uncertainty:.24,ood_score:.29,signal_quality:.62,methodological_instability:.45,abstained:true,abstention_reasons:['HIGH_EPISTEMIC_UNCERTAINTY']},
]

function Badge({mode}:{mode:Mode}) {
  const cls = mode === 'Connected research backend' ? 'ok' : mode === 'Synthetic demonstration' ? 'warn' : 'bad'
  return <div className={`mode ${cls}`} aria-live="polite"><span aria-hidden="true">●</span>{mode}</div>
}
function Card({title,children}:{title:string,children:ReactNode}) { return <section className="card"><h2>{title}</h2>{children}</section> }
function pct(x:number|undefined|null){ return Number.isFinite(x) ? `${((x as number)*100).toFixed(1)}%` : '—' }
function uid(prefix:string){ return `${prefix}-${crypto.randomUUID()}` }

function CalibrationChart({points}:{points:CalibrationPoint[]}) {
  if(!points.length) return <p>Calibration curve unavailable for unlabeled inference.</p>
  const xy=(x:number,y:number)=>`${20+x*180},${200-y*180}`
  const poly=points.map(p=>xy(p.mean_predicted_probability,p.observed_expert_positive_rate)).join(' ')
  return <div><svg className="chart" viewBox="0 0 220 220" role="img" aria-label="Reliability diagram. X is predicted expert-label probability and Y is observed expert positive rate."><line x1="20" y1="200" x2="200" y2="20"/><polyline points={poly} fill="none" stroke="currentColor" strokeWidth="3"/>{points.map((p,i)=><circle key={i} cx={20+p.mean_predicted_probability*180} cy={200-p.observed_expert_positive_rate*180} r="4"/>)}</svg><p className="muted">Reliability diagram: perfect calibration follows the diagonal. Numerical values are listed below.</p></div>
}
function RiskChart({points,label}:{points:RiskPoint[];label:string}) {
  if(!points.length) return null
  const maxRisk=Math.max(...points.map(p=>p.risk),1e-9)
  const xy=(coverage:number,risk:number)=>`${20+(1-coverage)*360},${200-(risk/maxRisk)*180}`
  return <svg className="chart wide" viewBox="0 0 400 220" role="img" aria-label={`${label} risk coverage curve; lower risk at reduced coverage is preferable.`}><polyline points={points.map(p=>xy(p.coverage,p.risk)).join(' ')} fill="none" stroke="currentColor" strokeWidth="3"/>{points.map((p,i)=><circle key={i} cx={20+(1-p.coverage)*360} cy={200-(p.risk/maxRisk)*180} r="4"/>)}</svg>
}

export function App() {
  const [page,setPage] = useState<Page>('audit')
  const [mode,setMode] = useState<Mode>('Backend unavailable')
  const [modeDetail,setModeDetail] = useState('Checking backend…')
  const [datasets,setDatasets] = useState<Dataset[]>([])
  const [dataSources,setDataSources] = useState<DataSource[]>([])
  const [licenseAttested,setLicenseAttested] = useState(false)
  const [externalSourceKey,setExternalSourceKey] = useState('pennsieve-530')
  const [externalTargetKey,setExternalTargetKey] = useState('openneuro-ds004100')
  const [targetDefinition,setTargetDefinition] = useState('clinical SOZ consensus under the target dataset annotation protocol')
  const [externalModelProfile,setExternalModelProfile] = useState('NC-ONSET-CROSSCOHORT-CORE')
  const [overlapRows,setOverlapRows] = useState<OverlapRecord[]>([])
  const [externalStudy,setExternalStudy] = useState<StudyRun|null>(null)
  const [selectedDataset,setSelectedDataset] = useState('')
  const [file,setFile] = useState<File|null>(null)
  const [jobs,setJobs] = useState<Job[]>([])
  const [patients,setPatients] = useState<Patient[]>([])
  const [selectedPatient,setSelectedPatient] = useState('')
  const [seizures,setSeizures] = useState<Seizure[]>([])
  const [selectedSeizure,setSelectedSeizure] = useState('')
  const [electrodes,setElectrodes] = useState<Electrode[]>([])
  const [waveform,setWaveform] = useState<Waveform|null>(null)
  const [spectrum,setSpectrum] = useState<Spectrum|null>(null)
  const [models,setModels] = useState<Model[]>([])
  const [prediction,setPrediction] = useState<Prediction|null>(null)
  const [message,setMessage] = useState('')
  const [synthetic,setSynthetic] = useState(false)
  const [authenticated,setAuthenticated] = useState(isAuthenticated())
  const [review,setReview] = useState('uncertain')
  const [rationale,setRationale] = useState('')
  const [reliability,setReliability] = useState<Reliability|null>(null)
  const [consensusRows,setConsensusRows] = useState<CrossConsensus[]>([])
  const [reviews,setReviews] = useState<Review[]>([])
  const [reviewContact,setReviewContact] = useState('')
  const [preflightAudit,setPreflightAudit] = useState<PreflightAudit|null>(null)
  const [preflightRationale,setPreflightRationale] = useState('')
  const [preflightChecks,setPreflightChecks] = useState({trace:false,montage:false,timing:false,artifacts:false,coordinates:false})

  useEffect(()=>{
    completeLoginFromUrl().then(ok=>{ if(ok) setAuthenticated(true) }).catch(e=>setMessage(String(e)))
    backendMode().then(x=>{setMode(x.mode);setModeDetail(x.detail)})
  },[])

  const connected = mode === 'Connected research backend'
  const activeRows = useMemo(()=>synthetic ? syntheticRows : prediction?.output.rows ?? [],[synthetic,prediction])
  const selectedDatasetRecord = datasets.find(d=>d.id===selectedDataset)
  const selectedIsReal = !synthetic && Boolean(selectedDatasetRecord && ['managed','pennsieve'].includes(selectedDatasetRecord.source_type))
  const datasetMode = synthetic ? 'Synthetic Demonstration' : page==='external' ? 'External Validation' : selectedIsReal ? (prediction ? 'Real Dataset — Model Evaluation' : selectedDatasetRecord?.status==='processed' ? 'Real Dataset — Processed' : selectedDatasetRecord?.status==='audited' ? 'Real Dataset — Audited' : 'Real Dataset — Unprocessed') : connected ? 'No real dataset selected' : mode

  async function refreshDatasets(){
    if(!connected) return
    const x=await api<{items:Dataset[]}>('/api/v1/datasets'); setDatasets(x.items)
    if(!selectedDataset && x.items[0]) setSelectedDataset(x.items[0].id)
  }
  async function refreshDataSources(){ if(connected) setDataSources((await api<{items:DataSource[]}>('/api/v1/data-sources')).items) }
  async function refreshJobs(){ if(connected) setJobs((await api<{items:Job[]}>('/api/v1/jobs')).items) }
  async function refreshModels(){ if(connected) setModels((await api<{items:Model[]}>('/api/v1/models')).items) }
  useEffect(()=>{
    if(!connected) return
    void api<{items:DataSource[]}>('/api/v1/data-sources').then(x=>setDataSources(x.items)).catch(e=>setMessage(String(e)))
    void api<{items:Dataset[]}>('/api/v1/datasets').then(x=>{
      setDatasets(x.items)
      setSelectedDataset(current=>current || x.items[0]?.id || '')
    }).catch(e=>setMessage(String(e)))
    void api<{items:Job[]}>('/api/v1/jobs').then(x=>setJobs(x.items)).catch(e=>setMessage(String(e)))
    void api<{items:Model[]}>('/api/v1/models').then(x=>setModels(x.items)).catch(e=>setMessage(String(e)))
  },[connected])

  useEffect(()=>{
    if(!connected || !selectedDataset) return
    api<{items:Patient[]}>(`/api/v1/datasets/${selectedDataset}/patients`).then(x=>{setPatients(x.items);setSelectedPatient(x.items[0]?.id ?? '')}).catch(e=>setMessage(String(e)))
  },[connected,selectedDataset])
  useEffect(()=>{
    if(!connected || !selectedPatient) return
    api<{items:Seizure[]}>(`/api/v1/patients/${selectedPatient}/seizures`).then(x=>{setSeizures(x.items);setSelectedSeizure(x.items[0]?.id ?? '')}).catch(e=>setMessage(String(e)))
  },[connected,selectedPatient])
  useEffect(()=>{
    if(!connected || !selectedSeizure) return
    api<{items:Electrode[]}>(`/api/v1/seizures/${selectedSeizure}/electrodes`).then(x=>setElectrodes(x.items)).catch(e=>setMessage(String(e)))
  },[connected,selectedSeizure])

  function startSynthetic(){ setSynthetic(true); setMode('Synthetic demonstration'); setModeDetail('SYNTHETIC DEMONSTRATION — NOT PATIENT DATA'); setMessage('Synthetic interface data loaded. No backend or patient data are involved.') }
  async function createDataset(){
    const d=await api<Dataset>('/api/v1/datasets',{method:'POST',body:JSON.stringify({name:'Deidentified research dataset',source_type:'upload',deidentified_attested:true})})
    setDatasets(prev=>[d,...prev]); setSelectedDataset(d.id); setMessage(`Dataset ${d.name} created.`)
  }
  async function uploadSelected(){
    if(!file || !selectedDataset) return
    const init=await api<{upload_id:string}>('/api/v1/uploads/initiate',{method:'POST',body:JSON.stringify({dataset_id:selectedDataset,filename:file.name,content_type:file.type || 'application/zip',size_bytes:file.size})})
    const uploaded=await uploadFile(`/api/v1/uploads/${init.upload_id}/content`,file) as {sha256?:string}
    if(!uploaded.sha256) throw new Error('Upload checksum missing')
    await api(`/api/v1/uploads/${init.upload_id}/complete`,{method:'POST',body:JSON.stringify({sha256:uploaded.sha256})})
    setMessage('Upload completed and immutable dataset version recorded.'); await refreshDatasets()
  }
  async function runDatasetJob(kind:'audit'|'features'){
    if(!selectedDataset) return
    const path=kind==='audit'?`/api/v1/datasets/${selectedDataset}/audit`:`/api/v1/datasets/${selectedDataset}/features/extract`
    await api(path,{method:'POST',body:JSON.stringify({idempotency_key:uid(kind)})}); await refreshJobs(); await refreshDatasets(); setMessage(`${kind} job submitted.`)
  }
  async function train(target:'onset'|'spread',label_mode:'majority'|'soft',algorithm:'elastic_net'|'boosted_tree'){
    if(!selectedDataset) return
    await api('/api/v1/models/train',{method:'POST',body:JSON.stringify({idempotency_key:uid('train'),dataset_id:selectedDataset,target,label_mode,algorithm})})
    await refreshJobs(); await refreshModels(); setMessage(`${target} ${label_mode} ${algorithm} training submitted.`)
  }
  async function acquireManagedSource(source:DataSource){
    if(!licenseAttested) throw new Error('License attestation is required before real-data transfer.')
    await api(`/api/v1/data-sources/${source.key}/acquire`,{method:'POST',body:JSON.stringify({idempotency_key:uid('acquire'),version:source.version,license_attested:true})})
    setMessage(`${source.canonical_name} acquisition submitted with frozen version ${source.version}.`); await Promise.all([refreshDataSources(),refreshDatasets(),refreshJobs()])
  }
  async function runEvidenceJob(kind:'preflight'|'source-validation'){
    if(!selectedDataset) return
    await api(`/api/v1/datasets/${selectedDataset}/${kind}`,{method:'POST',body:JSON.stringify({idempotency_key:uid(kind)})})
    await refreshJobs(); setMessage(`${kind} evidence job submitted.`)
  }
  async function refreshPreflightEvidence(){
    if(!selectedDataset) return
    setPreflightAudit(await api<PreflightAudit>(`/api/v1/datasets/${selectedDataset}/audit`))
  }
  async function openPreflightArtifact(){
    const artifactId=preflightAudit?.details.preflight_html_artifact_id
    if(!artifactId) throw new Error('No preflight HTML artifact is available yet.')
    const signed=await api<{download_url:string}>(`/api/v1/artifacts/${artifactId}/download`)
    const opened=window.open(signed.download_url,'_blank','noopener,noreferrer')
    if(!opened) setMessage('Browser blocked the preflight artifact window; allow popups for this site and retry.')
  }
  async function signoffPreflight(disposition:'PASS'|'FAIL'){
    if(!selectedDataset||!preflightAudit) return
    const details=preflightAudit.details
    if(!details.preflight_patient||!details.preflight_report_sha256) throw new Error('Preflight patient/hash evidence is incomplete.')
    if(disposition==='PASS'&&!Object.values(preflightChecks).every(Boolean)) throw new Error('PASS requires all five manual engineering review attestations.')
    if(!preflightRationale.trim()) throw new Error('A concrete manual-review rationale is required.')
    await api(`/api/v1/datasets/${selectedDataset}/preflight-signoff`,{method:'POST',body:JSON.stringify({
      patient_id:details.preflight_patient,
      preflight_report_sha256:details.preflight_report_sha256,
      disposition,
      rationale:preflightRationale.trim(),
      confirm_trace:preflightChecks.trace,
      confirm_montage:preflightChecks.montage,
      confirm_timing:preflightChecks.timing,
      confirm_artifacts:preflightChecks.artifacts,
      confirm_coordinates:preflightChecks.coordinates,
    })})
    setMessage(`Manual preflight ${disposition} recorded against ${details.preflight_report_sha256.slice(0,12)}…`)
    setPreflightRationale(''); await refreshPreflightEvidence()
  }
  function acquiredSource(key:string){ return dataSources.find(x=>x.key===key)?.acquisition?.dataset_id ?? '' }
  async function refreshOverlap(targetDatasetId:string){
    const result=await api<{items:OverlapRecord[]}>(`/api/v1/datasets/${targetDatasetId}/overlap`); setOverlapRows(result.items)
  }
  async function assessExternalOverlap(){
    const sourceId=acquiredSource(externalSourceKey); const targetId=acquiredSource(externalTargetKey)
    if(!sourceId||!targetId) throw new Error('Both source and target datasets must be acquired before overlap assessment.')
    await api(`/api/v1/datasets/${sourceId}/overlap/${targetId}/assess`,{method:'POST',body:JSON.stringify({idempotency_key:uid('overlap')})})
    await refreshJobs(); await refreshOverlap(targetId); setMessage('Cross-dataset identity/overlap assessment completed or queued. Unknown identity evidence remains UNRESOLVED.')
  }
  async function startExternalValidation(){
    const sourceId=acquiredSource(externalSourceKey); const targetId=acquiredSource(externalTargetKey)
    if(!sourceId||!targetId) throw new Error('Both source and target datasets must be acquired before external validation.')
    const started=await api<{study_run_id:string;job_id:string;state:string}>('/api/v1/studies/external-validation',{method:'POST',body:JSON.stringify({idempotency_key:uid('external'),source_dataset_id:sourceId,target_dataset_id:targetId,source_dataset_key:externalSourceKey,target_dataset_key:externalTargetKey,target_definition:targetDefinition,model_profile:externalModelProfile})})
    setExternalStudy(await api<StudyRun>(`/api/v1/studies/${started.study_run_id}`)); await refreshJobs()
  }
  async function loadReliability(predictionId:string){ setReliability(await api<Reliability>(`/api/v1/predictions/${predictionId}/reliability`)) }
  async function loadConsensus(){ if(!selectedDataset) return; const x=await api<{items:CrossConsensus[]}>(`/api/v1/datasets/${selectedDataset}/cross-seizure-consensus`); setConsensusRows(x.items) }
  async function loadReviews(predictionId:string){ const x=await api<{items:Review[]}>(`/api/v1/predictions/${predictionId}/reviews`); setReviews(x.items) }
  async function predict(model:Model){
    if(!selectedDataset) return
    const detail=await api<{feature_schema_hash:string;preprocessing_version:string}>(`/api/v1/models/${model.id}`)
    const job=await api<{job_id:string}>('/api/v1/consensus/predict',{method:'POST',body:JSON.stringify({idempotency_key:uid('predict'),dataset_id:selectedDataset,model_id:model.id,feature_schema_hash:detail.feature_schema_hash,preprocessing_version:detail.preprocessing_version})})
    const stored=await api<Job>(`/api/v1/jobs/${job.job_id}`)
    const pid=stored.result?.prediction_id
    if(typeof pid==='string') {
      const loaded=await api<Prediction>(`/api/v1/predictions/${pid}`); setPrediction(loaded)
      await Promise.all([loadReliability(pid),loadConsensus(),loadReviews(pid)])
    }
    await refreshJobs()
  }
  async function loadWaveform(){
    if(!selectedSeizure) return
    const s=seizures.find(x=>x.id===selectedSeizure); const start=Math.max(0,(s?.onset_s ?? 5)-5)
    setWaveform(await api<Waveform>(`/api/v1/seizures/${selectedSeizure}/waveforms?start_s=${start}&duration_s=15&montage=bipolar`))
    setSpectrum(await api<Spectrum>(`/api/v1/seizures/${selectedSeizure}/spectra?start_s=${start}&duration_s=15&montage=bipolar`))
  }
  async function submitReview(){
    if(!prediction) return
    const [seizure_id,electrode_id]=reviewContact ? reviewContact.split('|',2) : [undefined,undefined]
    await api(`/api/v1/predictions/${prediction.id}/reviews`,{method:'POST',body:JSON.stringify({disposition:review,rationale,seizure_id,electrode_id})}); setMessage('Review disposition appended to immutable review history.'); setRationale('')
    await Promise.all([loadReviews(prediction.id),loadConsensus()])
  }
  async function generateReport(){
    if(!prediction) return
    const j=await api<{job_id:string}>('/api/v1/reports/generate',{method:'POST',body:JSON.stringify({idempotency_key:uid('report'),prediction_id:prediction.id})})
    const status=await api<Job>(`/api/v1/jobs/${j.job_id}`); const rid=status.result?.report_id
    if(typeof rid!=='string') throw new Error('Report job did not return a report id')
    const report=await api<{metadata:{artifacts:Record<string,string>}}>(`/api/v1/reports/${rid}`)
    const bundle=report.metadata.artifacts?.['reproducibility-package.zip']
    if(bundle){ const signed=await api<{download_url:string}>(`/api/v1/artifacts/${bundle}/download`); const blob=await apiDownload(signed.download_url); const a=document.createElement('a'); a.href=URL.createObjectURL(blob); a.download='neuroconsensus-reproducibility-package.zip'; a.click(); URL.revokeObjectURL(a.href) }
    setMessage('Reproducibility report generated from stored artifacts.')
  }

  return <div className="app">
    <header className="top"><div><div className="brand">NeuroConsensus</div><div className="subtitle">Uncertainty-aware SEEG research platform</div></div><div className="authline"><Badge mode={mode}/>{oidcConfigured()&&!authenticated&&<button onClick={()=>void beginLogin()}>Sign in</button>}{authenticated&&<button onClick={logout}>Sign out</button>}</div></header>
    <div className="boundary"><strong>Retrospective research only.</strong> Estimates expert-consensus labeling, not biological ground truth. Not diagnostic and not for surgical recommendations.</div>
    {synthetic&&<div className="synthetic">SYNTHETIC DEMONSTRATION — NOT PATIENT DATA</div>}
    <div className={`datasetmode ${selectedIsReal?'real':''}`}>{datasetMode}</div>
    <div className="layout"><nav className="nav" aria-label="Primary">{pages.map(([id,label])=><button key={id} className={page===id?'active':''} onClick={()=>setPage(id)}>{label}</button>)}</nav><main>
      <div className="hero"><div><h1>{pages.find(p=>p[0]===page)?.[1]}</h1><p>{modeDetail}</p></div><div className="actions"><button onClick={startSynthetic}>Synthetic demo</button><button disabled={!connected} onClick={()=>void createDataset().catch(e=>setMessage(String(e)))}>Create dataset</button></div></div>
      {message&&<div className="notice" role="status">{message}</div>}
      {(selectedIsReal||page==='external')&&!synthetic&&<div className="realdata-banner"><strong>Research use only.</strong> Predictions estimate expert annotation behavior under the validated task definition. They do not establish biological seizure origin and must not be used for diagnosis or surgical decisions.</div>}
      {page==='sources'&&<div className="grid"><Card title="Frozen R1 data-source registry"><label className="licensecheck"><input type="checkbox" checked={licenseAttested} onChange={e=>setLicenseAttested(e.target.checked)}/> I have reviewed the source license and authorize this research-data transfer.</label>{dataSources.length?<table><thead><tr><th>Source</th><th>Version</th><th>License</th><th>Role</th><th>Compatibility</th><th>Status</th><th>Acquisition</th></tr></thead><tbody>{dataSources.map(source=><tr key={source.key}><td><b>{source.canonical_name}</b><br/><small>{source.key} · {source.provider}</small>{source.source_drift_note&&<div className="drift">Source drift: {source.source_drift_note}</div>}{source.requires_overlap_resolution&&<div className="drift">Overlap evidence required: {source.overlap_risk}</div>}{source.source_notes?.map((note,i)=><div key={i}><small>{note}</small></div>)}</td><td>{source.version}{source.observed_latest_version&&source.observed_latest_version!==source.version?<><br/><small>upstream {source.observed_latest_version}</small></>:null}</td><td>{source.license}</td><td>{source.intended_role}</td><td>{source.compatibility_class}<br/><small>{source.primary_task_compatibility}</small><br/><small>{source.supported_model_profiles?.join(', ')||'no model profile until audit'}</small></td><td>{source.registry_status}</td><td>{source.acquisition?<><b>{source.acquisition.state}</b><br/><small>{source.acquisition.dataset_fingerprint?.slice(0,12)??'fingerprint pending'}</small></>:<button disabled={!connected||!licenseAttested||source.provider==='epilepsy_science'} onClick={()=>void acquireManagedSource(source).catch(e=>setMessage(String(e)))}>Acquire pinned version</button>}</td></tr>)}</tbody></table>:<p>No registry data loaded.</p>}</Card><Card title="Evidence semantics"><p>Download is not validation. A source remains distinct from structural audit, one-patient preflight, annotation validation, feature extraction, model evaluation, and external validation.</p><p><b>No source is shown as validated merely because bytes exist.</b></p></Card></div>}
      {page==='audit'&&<div className="grid"><Card title="Managed datasets"><div className="actions"><select aria-label="Dataset" value={selectedDataset} onChange={e=>{setSelectedDataset(e.target.value);setPreflightAudit(null)}}><option value="">Select dataset</option>{datasets.map(d=><option value={d.id} key={d.id}>{d.name} · {d.status}</option>)}</select><input aria-label="BIDS ZIP" type="file" accept=".zip,application/zip" onChange={e=>setFile(e.target.files?.[0]??null)}/><button disabled={!connected||!selectedDataset||!file} onClick={()=>void uploadSelected().catch(e=>setMessage(String(e)))}>Upload BIDS ZIP</button><button disabled={!connected||!selectedDataset} onClick={()=>void runDatasetJob('audit').catch(e=>setMessage(String(e)))}>Audit</button><button disabled={!connected||!selectedDataset} onClick={()=>void runDatasetJob('features').catch(e=>setMessage(String(e)))}>Extract features</button><button disabled={!connected||!selectedDataset} onClick={()=>void runEvidenceJob('preflight').catch(e=>setMessage(String(e)))}>Run one-patient preflight</button><button disabled={!connected||!selectedDataset} onClick={()=>void runEvidenceJob('source-validation').catch(e=>setMessage(String(e)))}>Reproduce source validation</button></div>{datasets.length?<table><thead><tr><th>Name</th><th>Status</th><th>Source</th></tr></thead><tbody>{datasets.map(d=><tr key={d.id}><td>{d.name}</td><td>{d.status}</td><td>{d.source_type}</td></tr>)}</tbody></table>:<p>No backend dataset records are available.</p>}</Card><Card title="Manual preflight evidence"><div className="actions"><button disabled={!connected||!selectedDataset} onClick={()=>void refreshPreflightEvidence().catch(e=>setMessage(String(e)))}>Load current preflight evidence</button><button disabled={!preflightAudit?.details.preflight_html_artifact_id} onClick={()=>void openPreflightArtifact().catch(e=>setMessage(String(e)))}>Open reviewed preflight artifact</button></div>{preflightAudit?<><p><b>Patient:</b> {preflightAudit.details.preflight_patient??'—'} · <b>Automated:</b> {preflightAudit.details.preflight_automated_passed?'PASS':'not passed'} · <b>Manual:</b> {preflightAudit.details.manual_preflight_signed?'PASS':'pending'}</p><p><b>Report SHA-256:</b> <code>{preflightAudit.details.preflight_report_sha256??'not available'}</code></p>{preflightAudit.details.preflight_warnings?.length?<p>Warnings: {preflightAudit.details.preflight_warnings.join(' · ')}</p>:null}<div className="checklist"><label><input type="checkbox" checked={preflightChecks.trace} onChange={e=>setPreflightChecks(v=>({...v,trace:e.target.checked}))}/> I reviewed bounded traces and signal units.</label><label><input type="checkbox" checked={preflightChecks.montage} onChange={e=>setPreflightChecks(v=>({...v,montage:e.target.checked}))}/> I reviewed montage/reference/channel mapping.</label><label><input type="checkbox" checked={preflightChecks.timing} onChange={e=>setPreflightChecks(v=>({...v,timing:e.target.checked}))}/> I reviewed event/annotation timing alignment.</label><label><input type="checkbox" checked={preflightChecks.artifacts} onChange={e=>setPreflightChecks(v=>({...v,artifacts:e.target.checked}))}/> I reviewed artifact and signal-quality handling.</label><label><input type="checkbox" checked={preflightChecks.coordinates} onChange={e=>setPreflightChecks(v=>({...v,coordinates:e.target.checked}))}/> I reviewed coordinate provenance/space.</label></div><textarea aria-label="Preflight review rationale" placeholder="Concrete observations from the reviewed artifact" value={preflightRationale} onChange={e=>setPreflightRationale(e.target.value)}/><div className="actions"><button disabled={!preflightAudit.details.preflight_report_sha256||preflightAudit.details.manual_preflight_signed} onClick={()=>void signoffPreflight('PASS').catch(e=>setMessage(String(e)))}>Sign PASS against this hash</button><button disabled={!preflightAudit.details.preflight_report_sha256} onClick={()=>void signoffPreflight('FAIL').catch(e=>setMessage(String(e)))}>Record FAIL</button></div></>:<p>Load the current audit after the automated one-patient preflight. Manual approval is bound to the exact report hash; stale evidence is rejected.</p>}</Card><Card title="Audit contract"><ul><li>BIDS structure, channel/event/electrode metadata</li><li>sampling frequency, bad channels, annotations and seizure timing</li><li>duplicate identifiers, class balance, checksums and coordinate availability</li></ul></Card></div>}
      {page==='jobs'&&<Card title="Durable job status"><button disabled={!connected} onClick={()=>void refreshJobs().catch(e=>setMessage(String(e)))}>Refresh jobs</button>{jobs.length?<table><thead><tr><th>Type</th><th>State</th><th>Stage</th><th>Progress</th><th>Error</th></tr></thead><tbody>{jobs.map(j=><tr key={j.id}><td>{j.type}</td><td>{j.state}</td><td>{j.stage??'—'}</td><td>{(j.progress*100).toFixed(0)}%</td><td>{j.error?.code??'—'}</td></tr>)}</tbody></table>:<p>No jobs.</p>}</Card>}
      {page==='eeg'&&<div className="grid"><Card title="Bounded waveform viewer"><div className="actions"><select aria-label="Patient" value={selectedPatient} onChange={e=>setSelectedPatient(e.target.value)}>{patients.map(p=><option value={p.id} key={p.id}>{p.research_id}</option>)}</select><select aria-label="Seizure" value={selectedSeizure} onChange={e=>setSelectedSeizure(e.target.value)}>{seizures.map(s=><option value={s.id} key={s.id}>{s.research_id} · {s.seizure_type}</option>)}</select><button disabled={!connected||!selectedSeizure} onClick={()=>void loadWaveform().catch(e=>setMessage(String(e)))}>Load 15 s preview</button></div>{waveform?<div><p>{waveform.channels.length} channels · {waveform.sfreq} Hz · {waveform.montage}</p><div className="trace" role="img" aria-label="Waveform textual summary">{waveform.channels.slice(0,6).map((ch,i)=><div key={ch}><b>{ch}</b> · {waveform.samples[i]?.length??0} samples · range {Math.min(...(waveform.samples[i]??[0])).toExponential(2)} to {Math.max(...(waveform.samples[i]??[0])).toExponential(2)}</div>)}</div></div>:<div className="empty">No waveform artifact selected.</div>}</Card><Card title="PSD / spectrogram">{spectrum?<p>PSD channels: {spectrum.psd.length}; spectrogram frames: {spectrum.spectrogram?.times_s.length??0}. Numerical data came from the bounded backend artifact.</p>:<p>No spectrum loaded.</p>}</Card></div>}
      {page==='map'&&<Card title="Electrode view">{activeRows.length?<div className="contacts">{activeRows.map(r=><div className="contact" key={`${r.seizure_id}-${r.electrode_id}`}><b>{r.electrode_id}</b><span>{prediction?.output.target??'onset'} probability {pct(r.onset_consensus_probability??r.spread_consensus_probability)}</span><span>Epistemic {r.epistemic_uncertainty.toFixed(3)}</span><span>OOD {r.ood_score.toFixed(3)}</span><span>Method instability {r.methodological_instability?.toFixed(3)??'unavailable'}</span><span>{r.abstained?`ABSTAIN: ${r.abstention_reasons.join(', ')}`:'Retained'}</span></div>)}</div>:electrodes.length?<div className="contacts">{electrodes.map(e=><div className="contact" key={e.id}><b>{e.name}</b><span>{e.x_mm==null?'Coordinates unavailable':`(${e.x_mm?.toFixed(1)}, ${e.y_mm?.toFixed(1)}, ${e.z_mm?.toFixed(1)}) mm`}</span></div>)}</div>:<p>No coordinates/results loaded. Missing coordinates produce a ranked-contact view, never a fake anatomical map.</p>}</Card>}
      {page==='comparison'&&<Card title="Expert and model comparison"><div className="actions">{models.map(m=><button key={m.id} disabled={!connected||!m.validated} onClick={()=>void predict(m).catch(e=>setMessage(String(e)))}>{m.name}</button>)}</div>{activeRows.length>0&&<table><thead><tr><th>Contact</th><th>Expert votes</th><th>Individual experts</th><th>Probability</th><th>Observed ambiguity</th><th>Predicted ambiguity</th><th>Abstention</th></tr></thead><tbody>{activeRows.map(r=><tr key={`${r.seizure_id}-${r.electrode_id}`}><td>{r.electrode_id}</td><td>{pct(r.onset_expert_vote_proportion??r.spread_expert_vote_proportion)}</td><td>{r.individual_expert_labels?Object.entries(r.individual_expert_labels).map(([k,v])=>`${k}:${v?'yes':'no'}`).join(' · '):'unlabeled'}</td><td>{pct(r.onset_consensus_probability??r.spread_consensus_probability)}</td><td>{r.observed_clinical_ambiguity?.toFixed(3)??'unlabeled'}</td><td>{r.predicted_clinical_ambiguity.toFixed(3)}</td><td>{r.abstained?r.abstention_reasons.join(', '):'retained'}</td></tr>)}</tbody></table>}<div className="actions"><button disabled={!connected||!selectedDataset} onClick={()=>void train('onset','majority','elastic_net').catch(e=>setMessage(String(e)))}>Train hard onset elastic net</button><button disabled={!connected||!selectedDataset} onClick={()=>void train('onset','soft','elastic_net').catch(e=>setMessage(String(e)))}>Train soft onset elastic net</button><button disabled={!connected||!selectedDataset} onClick={()=>void train('spread','soft','elastic_net').catch(e=>setMessage(String(e)))}>Train soft spread elastic net</button><button disabled={!connected||!selectedDataset} onClick={()=>void train('onset','soft','boosted_tree').catch(e=>setMessage(String(e)))}>Train exploratory boosted tree</button></div></Card>}
      {page==='uncertainty'&&<div className="grid"><Card title="Separated uncertainty"><div className="metricgrid"><div><b>Observed clinical ambiguity</b><p>Expert-vote entropy, labeled data only.</p></div><div><b>Predicted clinical ambiguity</b><p>Entropy of calibrated expert-label probability.</p></div><div><b>Epistemic uncertainty</b><p>Patient-bootstrap prediction dispersion.</p></div><div><b>OOD uncertainty</b><p>Training feature-space distance.</p></div><div><b>Signal-quality uncertainty</b><p>Artifacts, flatline and inadequate signal.</p></div><div><b>Methodological instability</b><p>Prespecified preprocessing variation; unavailable until sensitivity run.</p></div></div></Card><Card title="Calibration and reliability">{reliability?<><CalibrationChart points={reliability.calibration_curve}/>{reliability.calibration_curve.length>0&&<table><thead><tr><th>Predicted</th><th>Observed expert rate</th><th>Expert decisions</th></tr></thead><tbody>{reliability.calibration_curve.map((p,i)=><tr key={i}><td>{p.mean_predicted_probability.toFixed(3)}</td><td>{p.observed_expert_positive_rate.toFixed(3)}</td><td>{p.expert_decisions}</td></tr>)}</tbody></table>}</>:<p>No prediction reliability data loaded.</p>}</Card><Card title="Risk–coverage">{reliability&&Object.entries(reliability.risk_coverage).length?Object.entries(reliability.risk_coverage).map(([name,points])=><div key={name}><h3>{name}</h3><RiskChart points={points} label={name}/><p>{points.map(p=>`${(p.coverage*100).toFixed(0)}% coverage → risk ${p.risk.toFixed(3)}`).join(' · ')}</p></div>):<p>Risk–coverage requires labeled seizure-level outcomes.</p>}</Card><Card title="Patient-level performance and abstention">{reliability?<><p>{reliability.abstention.abstained_contacts}/{reliability.abstention.contacts} contacts abstained. OOD flagged: {reliability.ood.flagged_contacts}. Expert-ambiguity association: {reliability.expert_disagreement_association?.toFixed(3)??'non-estimable'}.</p>{reliability.patient_performance.length>0&&<table><thead><tr><th>Patient</th><th>Expert Brier</th><th>Decisions</th></tr></thead><tbody>{reliability.patient_performance.map(p=><tr key={p.patient_id}><td>{p.patient_id}</td><td>{p.expert_brier.toFixed(4)}</td><td>{p.expert_decisions}</td></tr>)}</tbody></table>}<p>Preprocessing sensitivity: {reliability.preprocessing_sensitivity.available?`mean ${reliability.preprocessing_sensitivity.mean_instability?.toFixed(3)}`:'not yet estimated'}.</p></>:<p>No prediction loaded.</p>}</Card></div>}
      {page==='external'&&<div className="grid"><Card title="Frozen cross-dataset evaluation"><div className="actions"><label>Training source<select value={externalSourceKey} onChange={e=>setExternalSourceKey(e.target.value)}>{dataSources.filter(x=>x.acquisition?.dataset_id).map(x=><option key={x.key} value={x.key}>{x.key} · {x.version}</option>)}</select></label><label>External target<select value={externalTargetKey} onChange={e=>setExternalTargetKey(e.target.value)}>{dataSources.filter(x=>x.acquisition?.dataset_id).map(x=><option key={x.key} value={x.key}>{x.key} · {x.version}</option>)}</select></label></div><label>Model profile<select value={externalModelProfile} onChange={e=>setExternalModelProfile(e.target.value)}><option value="NC-ONSET-CROSSCOHORT-CORE">NC-ONSET-CROSSCOHORT-CORE</option><option value="NC-INTERICTAL-SOZ">NC-INTERICTAL-SOZ</option></select></label><label>Target label semantics<textarea rows={3} value={targetDefinition} onChange={e=>setTargetDefinition(e.target.value)}/></label><div className="actions"><button disabled={!connected||externalSourceKey===externalTargetKey} onClick={()=>void assessExternalOverlap().catch(e=>setMessage(String(e)))}>Assess cohort overlap</button><button disabled={!connected||externalSourceKey===externalTargetKey} onClick={()=>void startExternalValidation().catch(e=>setMessage(String(e)))}>Start frozen external validation</button></div><p>External validation is blocked unless a persisted overlap investigation reaches <code>NO_EVIDENCE_OF_OVERLAP</code> and both datasets support the selected model profile. The browser cannot override either gate. UEO-dependent onset transfer to ds003876 is rejected; use a separately trained interictal SOZ profile.</p></Card><Card title="Overlap evidence">{overlapRows.length?<table><thead><tr><th>Source</th><th>Target</th><th>Status</th></tr></thead><tbody>{overlapRows.map((r,i)=><tr key={`${r.source}-${r.target}-${i}`}><td>{r.source}</td><td>{r.target}</td><td>{r.status}</td></tr>)}</tbody></table>:<p>No persisted overlap assessment loaded.</p>}</Card><Card title="Study result">{externalStudy?<><p><b>State:</b> {externalStudy.state}</p><p>{JSON.stringify(externalStudy.result??{},null,2)}</p></>:<p>No external-validation run loaded. Poor or non-estimable performance is displayed rather than hidden.</p>}</Card></div>}
      {page==='consensus'&&<Card title="Cross-seizure contact consensus"><button disabled={!connected||!selectedDataset} onClick={()=>void loadConsensus().catch(e=>setMessage(String(e)))}>Refresh consensus</button>{consensusRows.length?<table><thead><tr><th>Contact</th><th>Seizures</th><th>High-rank recurrence</th><th>Mean onset</th><th>Mean spread</th><th>Onset variability</th><th>Method instability</th><th>Reviewer</th></tr></thead><tbody>{consensusRows.map(r=><tr key={r.contact}><td>{r.contact}</td><td>{r.seizures_observed}</td><td>{pct(r.high_rank_recurrence)}</td><td>{pct(r.mean_onset_probability)}</td><td>{pct(r.mean_spread_probability)}</td><td>{r.onset_variability?.toFixed(3)??'—'}</td><td>{r.mean_methodological_instability?.toFixed(3)??'—'}</td><td>{r.latest_reviewer_disposition??'unreviewed'}</td></tr>)}</tbody></table>:<p>No compatible persisted onset/spread predictions are available.</p>}</Card>}
      {page==='review'&&<Card title="Auditable human review"><div className="actions"><select aria-label="Review target" value={reviewContact} onChange={e=>setReviewContact(e.target.value)}><option value="">Whole prediction</option>{prediction?.output.rows.map(r=><option key={`${r.seizure_id}|${r.electrode_id}`} value={`${r.seizure_id}|${r.electrode_id}`}>{r.seizure_id} · {r.electrode_id}</option>)}</select><select value={review} onChange={e=>setReview(e.target.value)}>{['accept','reject','uncertain','needs_additional_review','exclude_artifact'].map(x=><option key={x}>{x}</option>)}</select><button disabled={!connected||!prediction} onClick={()=>void submitReview().catch(e=>setMessage(String(e)))}>Append disposition</button></div><label>Rationale<textarea disabled={!connected||!prediction} rows={4} value={rationale} onChange={e=>setRationale(e.target.value)}/></label><p>Prior model outputs and reviewer history are never overwritten.</p>{reviews.length>0&&<table><thead><tr><th>Time</th><th>Reviewer</th><th>Target</th><th>Disposition</th><th>Rationale</th></tr></thead><tbody>{reviews.map(r=><tr key={r.id}><td>{new Date(r.created_at).toLocaleString()}</td><td>{r.reviewer}</td><td>{r.electrode_id?`${r.seizure_id} · ${r.electrode_id}`:'whole prediction'}</td><td>{r.disposition}</td><td>{r.rationale??'—'}</td></tr>)}</tbody></table>}</Card>}
      {page==='exports'&&<Card title="Reproducibility package"><p>Generates safe CSV, JSON, HTML, analysis receipt, reviewer dispositions and a ZIP package from durable artifacts.</p><button disabled={!connected||!prediction} onClick={()=>void generateReport().catch(e=>setMessage(String(e)))}>Generate and download package</button></Card>}
    </main></div>
  </div>
}
