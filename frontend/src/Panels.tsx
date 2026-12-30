import { useEffect, useState, useRef, type ReactNode } from 'react'
import {Trace,verificationStatus} from './Trace'
import type {Turn} from './api'
import {createPortal} from 'react-dom'
import { Upload, BookMarked, ChevronRight, FileText, Search, Lock, X, ArrowRight, LoaderCircle, FlaskConical, SlidersHorizontal } from 'lucide-react'
import {api,message,defaultHybrid,hybridOptions,type HybridOptions,type Status,type Doc,type Detail,type Result,type Comparison,type Source,type Quality,type MemoryTrace} from './api'

export const methods = {hybrid:'混合检索', bm25:'BM25 关键词', vector:'向量检索'}
export function Dialog({close,title,children}:{close:()=>void,title:string,children:ReactNode}){
  const ref=useRef<HTMLDialogElement>(null)
  useEffect(()=>{
    const node=ref.current!
    node.showModal()
    return ()=>node.close()
  },[])
  // 删除记忆期间调用方会拒绝关闭，Esc 与关闭按钮都应遵守同一规则。
  return <dialog ref={ref} onCancel={e=>{e.preventDefault();close()}} onClick={e=>{if(e.target===ref.current)close()}}>
    <section><div className="row spread"><h2>{title}</h2><button className="icon" aria-label="关闭" onClick={close}><X/></button></div>{children}</section>
  </dialog>
}

export function TopK({k,change}:{k:number,change:(k:number)=>void}){
  return <label className="pill">Top-K <select aria-label="返回片段数量" value={k} onChange={e=>change(+e.target.value)}>
    {Array.from({length:10},(_,i)=><option key={i+1}>{i+1}</option>)}</select></label>
}

// 问答和实验各自保存选择。前三项只适用于混合检索，回答核验仅在问答页生效。
export function RetrievalSettings({status,options,change,busy,hybrid=true,guard,compact}:{
  status?:Status; options:HybridOptions; change:(next:HybridOptions)=>void; busy:boolean
  hybrid?:boolean; guard?:{enabled:boolean;available:boolean;change:(value:boolean)=>void};compact?:ReactNode
}){
  const [open,setOpen] = useState(false)
  const controls = [
    {key:'hierarchy', label:'父子分块', available:true, note:'用短片段检索，引用时还原所属原文。'},
    {key:'rewrite_llm', label:'DeepSeek 问题改写', available:status?.rewrite_available,
      note:'按需将问题和上轮问题发给 DeepSeek，补全指代或拆分复合问题。'},
    {key:'rerank', label:'Qwen3 Rerank 精排', available:status?.rerank_available,
      note:'将问题和候选片段发给阿里云，按相关度重新排序。'+
        (status?.document_store==='mysql'?'相同输入可复用 5 分钟内的精排分数。':'')},
  ] as const
  return <>
    <button type="button" className={'pill tuning'+(options.rewrite_llm||options.rerank||guard?.enabled?' active':'')} disabled={busy||!status}
      onClick={()=>setOpen(true)} aria-haspopup="dialog"><SlidersHorizontal/>检索设置</button>
    {open&&createPortal(<Dialog title={guard?'检索与回答设置':'混合检索设置'} close={()=>setOpen(false)}>
      {compact&&<div className="compactSettings">{compact}</div>}
      <div className="retrievalOptions">
        {hybrid&&controls.map(({key,label,available,note})=><label key={key}>
          <input type="checkbox" aria-label={label} checked={options[key]} disabled={!available}
            onChange={e=>change({...options,[key]:e.target.checked})}/>
          <span>{label}{!available&&'（未配置）'}<small>{note}</small></span>
        </label>)}
        {guard&&<label>
          <input type="checkbox" aria-label="回答核验" checked={guard.enabled} disabled={!guard.available}
            onChange={e=>guard.change(e.target.checked)}/>
          <span>回答核验{!guard.available&&'（请先开启模型回答）'}<small>适用于三种检索方式。额外调用 DeepSeek 核对问题、必要的上轮问题、候选原文和草稿，可能增加费用。核验完成后再展示答案。</small></span>
        </label>}
      </div>
      <p>设置即时生效。问答和检索实验分别设置。</p>
      {hybrid&&<p>改写和精排会单独调用云服务，可能产生费用。即使关闭「模型回答」或只做检索实验，已勾选的功能也会按需调用。</p>}
      <button type="button" className="primary" onClick={()=>setOpen(false)}>完成</button>
    </Dialog>,document.body)}
  </>
}

const rewrites={off:'未开启',rules:'规则改写',deepseek:'DeepSeek',fallback:'已回退至规则',skipped:'本次跳过'}
const rerankers={off:'未开启','qwen3-rerank':'Qwen3 Rerank',fallback:'已回退至初排',skipped:'本次跳过'}
const decisions={answer:'完整回答',partial:'部分回答',clarify:'请求补充信息',refuse:'拒答',fallback:'回退'}
const evidenceLabels={sufficient:'充分',partial:'仅支持部分问题',insufficient:'不足',ambiguous:'需要澄清',empty:'未命中原文',error:'检查异常'}

function QualityTrace({quality:q}:{quality:Quality}){
  return <div className="qualityTrace">
    <b>回答核验 · {decisions[q.decision]}</b>
    <p>原文依据　{evidenceLabels[q.evidence]}{q.calls?' · '+q.evidence_ms+' ms':''}</p>
    <p>草稿核验　{verificationStatus(q)}{q.calls!=null&&q.calls>=3?' · '+q.verify_ms+' ms':''}</p>
    {!!q.used_ids.length&&<p>选用原文　{q.used_ids.map(id=>'['+id+']').join(' ')}</p>}
    {q.unsupported>0&&<p>草稿中有 {q.unsupported} 项表述缺少依据。</p>}
    {q.reason&&<p>{q.reason}</p>}
  </div>
}

function scores(s:Source){
  return typeof s.rerank_score==='number'
    ? '初排 '+s.score.toFixed(5)+'　精排 '+s.rerank_score.toFixed(5)
    : s.score.toFixed(5)
}

export function Inspect({result,index,analysis,guarded,quality,memory,flow,turn}:{
  result:Result; index?:number; analysis?:boolean; guarded?:boolean; quality?:Quality; memory?:MemoryTrace; flow?:boolean; turn?:Turn
}){
  const trace = result.trace
  const [tab,setTab]=useState<'链路'|'原文'|'分析'|'提示'>(flow?'链路':analysis?'分析':'原文')
  const tabs=useRef<HTMLDivElement>(null)
  useEffect(()=>{
    const dialog=tabs.current?.closest('dialog')
    if(!dialog)return
    dialog.scrollTop=0
    if(index!=null&&tab==='原文'){
      const item=document.getElementById('hit-'+index)
      if(item)dialog.scrollTop=Math.max(0,item.offsetTop-126)
    }
  },[index,tab])
  return <>
    <div className="tabs traceTabs" ref={tabs}>
      {trace&&<button className={tab==='链路'?'chosen':''} onClick={()=>setTab('链路')}>执行链路</button>}
      <button className={tab==='原文'?'chosen':''} onClick={()=>setTab('原文')}>检索原文</button>
      <button className={tab==='分析'?'chosen':''} onClick={()=>setTab('分析')}>检索详情</button>
      <button className={tab==='提示'?'chosen':''} onClick={()=>setTab('提示')}>Prompt</button>
    </div>
    {tab==='链路'?<Trace result={result} turn={turn}/>:tab==='原文'? <>
      {!result.sources.length&&<p>没有找到可引用的原文。</p>}
      {result.sources.map((source,i)=><article key={source.id} id={'hit-'+i} className={'excerpt '+(i===index?'focus':'')}>
        <b>[{i+1}] {source.title || source.name}</b>
        <span>{source.name} · v{source.version} {source.location}</span>
        <p>{source.text}</p>
      </article>)}
    </>:tab==='提示'? <>
      {guarded&&<p>{quality?.generation_prompt?'回答核验会选取相关证据，下方为生成草稿时的实际提示词。':
        turn?.restoredQuery&&!result.prompt?'历史提示词已过期或未留存。可以切换到「检索原文」查看本轮证据。':
        quality?'本次未生成草稿，下方为检索上下文。':'下方为检索上下文，核验结束后可查看本次生成使用的提示词。'}</p>}
      <pre>{quality?.generation_prompt||result.prompt||(turn?.restoredQuery?'这轮历史的 Prompt 未保留。':'本轮没有构建提示词。')}</pre>
    </>:<>
      <p>检索问题</p><b>{result.query}</b>
      {quality&&<QualityTrace quality={quality}/>}
      {memory&&<div className="qualityTrace">
        <b>对话记忆</b>
        <p>近期保留 {memory.recent_turns} 轮 · 约 {memory.tokens} Token{memory.summarized&&' · 已更新摘要'}</p>
        <p>本轮取回 {memory.recalled} 条长期记忆，保存 {memory.saved} 条。</p>
        {memory.warning&&<p>{memory.warning}</p>}
      </div>}
      <p>检索方式　{result.method}　{result.elapsed_ms} ms</p>
      <p>向量模型　{result.embedding}</p>
      {trace && <>
        <p>文档来源　{trace.document_store==='mysql'?'MySQL':'本地文件'}</p>
        {result.method==='hybrid'&&<>
          {trace.hierarchy&&<p>父子分块　{trace.parents} 个原文片段 · {trace.segments} 个检索片段</p>}
          {!!trace.recovery_probes?.length&&<p>整句无命中，分句补查找到 {trace.recovery_hits} 个片段。{trace.recovery_probes.join(' / ')}</p>}
          {trace.rewrite_status&&trace.rewrite_status!=='off'&&<p>问题改写　{rewrites[trace.rewrite_status]}
            {trace.rewrite_reason&&' · '+trace.rewrite_reason}
            {trace.rewrite_status!=='skipped'&&trace.rewrite_ms!=null&&' · '+trace.rewrite_ms+' ms'}</p>}
          {!!trace.probes?.length&&<div>补充检索<ol>{trace.probes.map((q,i)=><li key={i}>{q}</li>)}</ol></div>}
          {trace.rerank_status&&trace.rerank_status!=='off'&&<p>精排　{rerankers[trace.rerank_status]}
            {trace.rerank_reason&&' · '+trace.rerank_reason}
            {trace.candidates!=null&&' · '+trace.candidates+' 个候选'}
            {trace.rerank_status!=='skipped'&&trace.rerank_ms!=null&&' · '+trace.rerank_ms+' ms'}</p>}
          {trace.rerank_calls!=null&&<p>精排调用　{trace.rerank_calls} 次
            {trace.rerank_cache&&trace.rerank_cache!=='bypass'&&
              ' · Redis '+{hit:'命中',miss:'未命中',error:'异常，已重新计算'}[trace.rerank_cache]}</p>}
        </>}
        {trace.vector_store!=='none'&&<p>向量检索　{{qdrant:'Qdrant',local:'本地余弦计算',tfidf:'本地 TF-IDF'}[trace.vector_store]}
          {trace.vector_store==='qdrant'&&' · 读取已建索引'}</p>}
        {trace.query_cache!=='bypass'&&<p>问题向量　Redis {{hit:'命中',miss:'未命中',error:'异常，已重新计算'}[trace.query_cache]}</p>}
      </>}
      {result.warning && <p>{result.warning}</p>}
      <small>分数仅用于比较同一次检索、同一排序阶段的结果。</small>
      {result.sources.map((s,i)=><p key={s.id}>[{i+1}] {s.title||s.name}　{scores(s)}</p>)}
    </>}
  </>
}

export function Library({status,refresh,login}:{status:Status,refresh:()=>void,login:()=>void}){
  const [docs,setDocs]=useState<Doc[]>()
  const [filter,setFilter]=useState('')
  const [open,setOpen]=useState<Detail>()
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  const [hint,setHint]=useState('')
  const [upload,setUpload]=useState(false)
  const [file,setFile]=useState<File>()
  const [access,setAccess]=useState('public')
  const reload=()=>api<Doc[]>('documents').then(setDocs).catch(e=>setError(message(e)))
  useEffect(()=>{void reload()},[])
  const filtered=(docs||[]).filter(d=>d.name.toLowerCase().includes(filter.trim().toLowerCase()))
  // 与服务端的同名替换规则一致，避免扩展名大小写变化后重置可见范围。
  const existing=(f?:File)=>docs?.find(d=>d.name.toLowerCase()===f?.name.trim().toLowerCase())
  const old=existing(file)
  async function handle(action:()=>Promise<void>){
    setBusy(true);setError('');setHint('')
    try{await action()}catch(e){setError(message(e))}finally{setBusy(false)}
  }
  function submit(){
    if(!file) return
    const form=new FormData()
    form.set('file',file)
    form.set('access',access)
    void handle(async()=>{
      const d=await api<Doc>('documents',form)
      setUpload(false);setFile(undefined)
      setHint(d.name+' 已保存，当前版本 v'+d.version+'，共 '+d.chunks+' 个片段。'+(d.index_warning||''))
      await reload();refresh()
    })
  }
  function toggle(d:Doc){
    void handle(async()=>{
      const changed=await api<Doc>('documents/'+encodeURIComponent(d.id),{active:!d.active},'PATCH')
      setHint(changed.name+(changed.active?' 已恢复。':' 已停用，后续检索将排除这份资料。')+(changed.index_warning||''))
      await reload();refresh()
    })
  }
  return <div className="panel">
    <div className="row spread heading"><div><h1>知识库</h1><p>已启用 {status.documents} 份资料，共 {status.chunks} 个知识片段</p></div>
      {status.admin?<button className="primary" onClick={()=>{setError('');setUpload(true);setFile(undefined);setAccess('public')}}><Upload/>上传文档</button>:
        <button className="primary" onClick={login}><Lock/>管理登录</button>}
    </div>
    <label className="filter"><Search/><input value={filter} onChange={e=>setFilter(e.target.value)} placeholder="搜索文档名称"/></label>
    {error&&!upload&&<p className="warn">{error}</p>}
    {hint&&<p className="hint">{hint}</p>}
    <div className="docs">
      {!docs?!error&&<p>正在读取资料…</p>:!filtered.length&&<p>没有找到文档。</p>}
      {filtered.map(d=><div key={d.id} className="doc row">
        <button disabled={busy} className="document row" onClick={()=>handle(async()=>setOpen(await api<Detail>('documents/'+encodeURIComponent(d.id))))}>
          <span className="tile"><FileText/></span><div><b>{d.name}</b>
            <small>v{d.version}　{d.chunks} 个片段　{d.access==='admin'?'仅管理可见':'公开'}{!d.active&&' · 已停用'}</small></div>
          <ChevronRight className="chevron"/>
        </button>
        {status.admin&&<button className="subtle" disabled={busy} onClick={()=>toggle(d)}>{d.active?'停用':'恢复'}</button>}
      </div>)}
    </div>
    {open&&<Dialog close={()=>setOpen(undefined)} title={open.document.name}>
      {open.chunks.map(c=><article className="excerpt" key={c.id}><b>{c.title}</b><span>{c.location}</span><p>{c.text}</p></article>)}
    </Dialog>}
    {upload&&<Dialog title="上传文档" close={()=>{if(!busy)setUpload(false)}}>
      <p>支持 MD、TXT、JSON、SRT、PDF 和 DOCX，单个文件限 5 MB。相同文件名会更新已有文档。</p>
      <input type="file" accept=".md,.txt,.json,.srt,.pdf,.docx" disabled={busy} onChange={e=>{
        const f=e.target.files?.[0];setFile(f)
        setAccess(existing(f)?.access||'public')
      }}/>
      {old&&<p className="warn">同名文档当前为 v{old.version}。请核对内容及可见范围后再更新。</p>}
      <p><label>可见范围　<select disabled={busy} value={access} onChange={e=>setAccess(e.target.value)}><option value="public">公开</option><option value="admin">仅管理员</option></select></label></p>
      {(status.cloud_embedding||status.mode==='cloud'||status.rerank_available)&&<p>
        {status.cloud_embedding&&'导入或恢复资料时，未缓存的片段会发送给阿里云生成向量，包括仅管理员可见的资料。'}
        {status.rerank_available&&'开启精排时，阿里云会收到问题和候选片段。'}
        {status.mode==='cloud'&&'开启模型回答时，DeepSeek 会收到问题和命中片段。'}
        {status.guard_available&&'开启回答核验后还会将问题、必要的上轮问题、候选原文和草稿发给 DeepSeek 检查。'}
        请勿上传敏感资料。
      </p>}
      {error&&<p className="warn">{error}</p>}
      <button disabled={busy||!file} className="primary" onClick={submit}>{busy?<><LoaderCircle className="spin"/>正在处理</>:old?'更新同名文档':'确认上传'}</button>
    </Dialog>}
  </div>
}

export function Laboratory({status}:{status?:Status}){
  const [text,setText]=useState('')
  const [k,setK]=useState(3)
  const [error,setError]=useState('')
  const [busy,setBusy]=useState(false)
  const [results,setResults]=useState<Comparison>()
  const [detail,setDetail]=useState<Result>()
  const [options,setOptions]=useState(defaultHybrid)
  const enabled=hybridOptions(options,status)
  async function compare(){
    if(!text.trim()||busy) return
    setBusy(true);setError('');setResults(undefined)
    try{setResults(await api<Comparison>('compare',{question:text.trim(),top_k:k,generate:false,...enabled}))}
    catch(e){setError(message(e))}
    finally{setBusy(false)}
  }
  return <div className="panel wide">
    <h1>检索实验</h1>
    <p>用同一个问题比较三种检索方法，观察命中原文、排名和耗时。分数只在同一列内比较。</p>
    <p>实验只检索原文，不生成回答。{status?.cloud_embedding&&'未缓存的问题会发送给阿里云生成向量。'}
      {enabled.rewrite_llm&&'已开启 DeepSeek 问题改写。'}{enabled.rerank&&'已开启阿里云精排。'}</p>
    <form className="row experiment" onSubmit={e=>{e.preventDefault();void compare()}}>
      <input value={text} disabled={busy} onChange={e=>{setText(e.target.value);setResults(undefined)}} placeholder="输入问题，例如 SQ-M06 包含月度答疑吗？"/>
      <TopK k={k} change={n=>{if(!busy){setK(n);setResults(undefined)}}}/>
      <RetrievalSettings status={status} options={enabled} busy={busy} change={next=>{setOptions(next);setResults(undefined)}}/>
      <button className="primary" disabled={!text.trim()||busy}>{busy?<LoaderCircle className="spin"/>:<FlaskConical/>}开始对比</button>
    </form>
    {error&&<p className="warn">{error}</p>}
    <div className="columns">
      {(['bm25','vector','hybrid'] as const).map((key,i)=>{
        const result=results?.[key]
        return <section key={key}><h3><BookMarked/>{methods[key]}</h3>
          {!result?<p>{['根据词语匹配文档，适合商品编码或课程名。','按向量相似度查找相关片段，实际效果取决于向量模型。','综合两路候选的排名，观察结果是否更符合问题。'][i]}</p>:
            <><small>{result.elapsed_ms} ms　{result.sources.length} 个片段</small>
            {result.warning&&<p className="warn">{result.warning}</p>}
            {result.sources.map((s,rank)=><article key={s.id} className="excerpt"><b>{rank+1}. {s.title||s.name}</b><span>{scores(s)}</span><p>{s.text}</p></article>)}
            <button className="textButton" onClick={()=>setDetail(result)}>查看详情<ArrowRight/></button></>}
        </section>
      })}
    </div>
    {detail&&<Dialog close={()=>setDetail(undefined)} title="检索结果"><Inspect result={detail}/></Dialog>}
  </div>
}
