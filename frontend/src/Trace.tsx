import {type ReactNode} from 'react'
import {Brain, Layers, Check, FileSearch, Search, TextSearch, Database, FileText, ShieldCheck,
  MessagesSquare, Network, ListOrdered, GitMerge, ScanSearch, Timer, LoaderCircle, Sparkles, type LucideIcon} from 'lucide-react'
import type {Quality,Result,Turn} from './api'
import './trace.css'

export const duration=(n:number)=>n>=1000?(n/1000).toFixed(2)+' s':n+' ms'
const count=(n?:number)=>n==null?'未记录':n+' 条'
type State='ok'|'off'|'warn'|'live'
type StepProps={icon:LucideIcon;name:string;ms?:number;state?:State;tag?:string;children?:ReactNode}

// 时长来自实际请求。未执行的步骤不给耗时，避免把未执行、无数据和零耗时混为一谈。
function Step({icon:Icon,name,ms,state='ok',tag,children}:StepProps){
  return <li className={'flowStep '+state}>
    <span className="flowIcon">{state==='live'?<LoaderCircle className="spin"/>:<Icon/>}</span>
    <div className="flowBody">
      <div className="flowName"><b>{name}</b>{tag&&<span>{tag}</span>}
        {ms!=null&&state!=='off'&&<time>{duration(ms)}</time>}</div>
      {children&&<div className="flowInfo">{children}</div>}
    </div>
  </li>
}

function Overview({result,turn}:{result:Result;turn?:Turn}){
  const d=turn?.done, q=d?.quality,m=d?.memory
  // 检索已含问题向量、规则补全和上下文装配，不再重复相加。留白部分是其他后端开销。
  const phases=[
    {name:'检索与准备',ms:result.elapsed_ms,color:'#18735e'},
    {name:'回答生成',ms:d?.generation_ms,color:'#637eb1'},
    {name:'证据与核验',ms:q?.calls?(q.evidence_ms+q.verify_ms):undefined,color:'#c07a38'},
    {name:'摘要压缩',ms:m?.compression_ms,color:'#8964a8'},
  ].filter(p=>p.ms!=null)
  const limit=Math.max(d?.elapsed_ms??0,phases.reduce((v,p)=>v+(p.ms??0),0))
  return <div className="flowHead">
    <div className="flowTotal"><Timer/>{d?'服务端总耗时':'检索与准备耗时'}
      <strong>{duration(d?.elapsed_ms??result.elapsed_ms)}</strong>
      <span>{result.sources.length} 条参考原文</span>
    </div>
    {limit>0&&<div className="durationBar" aria-hidden>{phases.map(p=>
      <i key={p.name} style={{width:((p.ms??0)/limit)*100+'%',background:p.color}}/>)}</div>}
    <div className="durationKey">{phases.map(p=><span key={p.name}><i style={{background:p.color}}/>
      {p.name} <b>{duration(p.ms!)}</b></span>)}</div>
  </div>
}

const cacheText={hit:'Redis 命中',miss:'Redis 未命中',error:'缓存异常',bypass:'未使用缓存'}
const storeText={qdrant:'Qdrant',tfidf:'本地 TF-IDF',local:'本地向量',none:'未执行'}
const probeText={off:'未开启',rules:'本地规则',skipped:'按规则跳过',deepseek:'DeepSeek',fallback:'已回退'}
const verifyText={passed:'通过',repaired:'已修正',skipped:'未执行',blocked:'已拦截',error:'调用异常'}
// 核验流程依次请求证据、草稿、核验。前两步也能返回 error，不能算作第三次调用。
export function verificationStatus(q:Quality){
  if(q.calls!=null&&q.calls<3)return q.verifier==='blocked'?'本地拦截':'未执行'
  return verifyText[q.verifier]
}
const answerText={cloud:'已回答',partial:'部分回答',clarify:'需补充信息',refused:'依据不足',fallback:'已回退',offline:'原文摘录',memory:'记忆操作'}

export function Trace({result,turn}:{result:Result;turn?:Turn}){
  const t=result.trace,d=turn?.done,m=d?.memory,q=d?.quality
  const experiment=!turn, live=turn&&!d&&!turn.error
  const hybrid=result.method==='hybrid'
  const rw=t?.rewrite_status??'off',rr=t?.rerank_status??'off'
  const miss=rr==='skipped'||rr==='off'
  const changed=turn&&turn.question!==result.query
  const checked=q&&verificationStatus(q)!=='未执行'
  const generated=d?.generation_ms!=null
  if(!t||d?.mode==='memory')return <p>本轮没有检索记录。</p>
  const skippedVector=t.vector_store==='none'
  const local=t.vector_store==='tfidf'
  const vectorFallback=local&&result.warning?.includes('TF-IDF')
  const recalled=t.keyword_hits!=null||t.vector_hits!=null
  const draftFailed=q?.calls===2&&q.verifier==='error'
  const generationFailed=draftFailed||(!q&&d?.mode==='fallback')
  const generating=live&&!turn.compressing
  const generationLabel=turn?.error?'中断':turn?.compressing?'已生成':
    d?(q&&generated?(draftFailed?'草稿异常':'草稿完成'):answerText[d.mode]):
    turn?.guarded?'处理中':'正在生成'
  return <div className="flow">
    <Overview result={result} turn={turn}/>
    <ol className="flowSteps">
      {m?.read_ms!=null&&<Step icon={MessagesSquare} name="读取会话" ms={m.read_ms}
        tag={m.warning?.includes('读取失败')?'读取失败':'Redis'} state={m.warning?.includes('读取失败')?'warn':'ok'}/>}
      <Step icon={Search} name="检索问题" ms={t.rule_ms} tag={changed?'已补全':'原问题'}>
        {changed&&<div className="flowPrior">{turn.question} →</div>}{result.query}
      </Step>
      {result.method!=='bm25'&&<Step icon={Database} name="问题向量" ms={t.embedding_ms}
        state={skippedVector?'off':vectorFallback||t.query_cache==='error'?'warn':local?'off':'ok'}
        tag={skippedVector?'未执行':vectorFallback?'向量化异常，已回退':local?'本地模式':cacheText[t.query_cache]}>
        {!skippedVector&&(local?'本轮使用本地 TF-IDF':result.embedding)}</Step>}
      <Step icon={Network} name={hybrid?'双路召回':'单路召回'}
        state={t.index_fallback?'warn':recalled?'ok':'off'}
        tag={t.index_fallback?'Qdrant 不可用，改用本地向量':recalled?undefined:'无召回记录'}>
        <div className="routes">
          {result.method!=='vector'&&<div className="keywordRoute"><div><TextSearch/>BM25 关键词</div>
            <strong>{count(t.keyword_hits)}</strong>{t.keyword_ms!=null&&<time>{duration(t.keyword_ms)}</time>}</div>}
          {result.method!=='bm25'&&<div className="vectorRoute"><div><ScanSearch/>{storeText[t.vector_store]}</div>
            <strong>{count(t.vector_hits)}</strong>{t.vector_ms!=null&&<time>{duration(t.vector_ms)}</time>}</div>}
        </div>
      </Step>
      {hybrid&&<>
        <Step icon={GitMerge} name="RRF 融合与筛选" ms={t.fusion_ms}
          state={t.fusion_hits==null?'off':'ok'} tag={t.fusion_hits==null?'无记录':count(t.fusion_hits)+'候选'}/>
        <Step icon={FileSearch} name="问题改写与补查" ms={t.rewrite_ms}
          state={rw==='fallback'?'warn':rw==='off'||rw==='skipped'?'off':'ok'} tag={probeText[rw]}>
          {t.probes?.map(v=><div key={v}>{v}</div>)}{t.rewrite_reason}
        </Step>
        <Step icon={ListOrdered} name="Qwen3 精排" ms={t.rerank_ms} state={miss?'off':rr==='fallback'?'warn':'ok'}
          tag={rr==='off'?'未开启':rr==='skipped'?'候选不足，跳过':rr==='fallback'?'保留初排':t.rerank_cache==='hit'?'复用分数':'已精排'}>
          {rr!=='off'&&<>{count(t.candidates)}候选{t.rerank_calls!=null&&' · 调用 '+t.rerank_calls+' 次'}
            {t.rerank_cache&&t.rerank_cache!=='bypass'&&' · '+cacheText[t.rerank_cache]}{t.rerank_reason&&' · '+t.rerank_reason}</>}
        </Step>
        {!!t.recovery_probes?.length&&<Step icon={Search} name="缺失证据补查" tag={count(t.recovery_hits)}>{t.recovery_probes.join(' / ')}</Step>}
      </>}
      <Step icon={Layers} name={t.hierarchy?'父块去重与原文回查':'原文回查'} ms={t.parent_ms}
        tag={result.sources.length?(t.document_store==='mysql'?'MySQL':'文件库')+' · '+count(t.parent_rows??result.sources.length):'未命中'}
        state={result.sources.length?'ok':'off'}/>
      {t.memory_ms!=null&&<Step icon={Brain} name="长期记忆" ms={t.memory_ms}
        tag={m?.warning?.includes('长期记忆暂不可用')?'暂不可用':m?'取回 '+m.recalled+' 条':live?'已查询':'未记录'}
        state={m?.warning?.includes('长期记忆暂不可用')?'warn':'ok'}/>}
      {t.prompt_ms!=null&&<Step icon={FileText} name="组装检索上下文" ms={t.prompt_ms} tag="LangChain"/>}
      {q&&<Step icon={ShieldCheck} name="原文证据检查" tag={q.evidence==='error'?'检查异常':q.calls?'已检查':'本地判断'}
        state={q.evidence==='error'?'warn':'ok'} ms={q.calls?q.evidence_ms:undefined}/>}
      {!experiment&&<Step icon={Sparkles} name={generated?'DeepSeek 生成':'回答'}
        ms={d?.generation_ms} state={turn?.error||generationFailed?'warn':generating?'live':generated||turn?.compressing?'ok':'off'}
        tag={generationLabel}/>}
      {!experiment&&<Step icon={ShieldCheck} name="回答核验"
        ms={q&&q.calls!=null&&q.calls>2?q.verify_ms:undefined}
        state={!checked?'off':q.verifier==='passed'?'ok':'warn'}
        tag={q?verificationStatus(q):turn?.guarded?(live?'等待结果':'未取得结果'):'未开启'}>
        {q&&d&&<>{answerText[d.mode]}{q.reason&&' · '+q.reason}</>}</Step>}
      {(turn?.compressing||m?.compression_ms!=null)&&<Step icon={Brain} name="滚动摘要"
        ms={m?.compression_ms} state={turn?.compressing?'live':m?.summarized?'ok':'warn'}
        tag={turn?.compressing?'正在压缩':m?.summarized?'已更新':'未完成'}>
        {m?.summarized&&m.compressed_tokens!=null?'近期原文减少约 '+m.compressed_tokens.toLocaleString()+' Token':''}</Step>}
      {m?.turn_id&&<Step icon={Check} name="保存会话" tag={'近期 '+m.recent_turns+' 轮'} />}
    </ol>
    {m?.warning&&<p className="warn">{m.warning}</p>}
    <small>召回数按每路候选计，同一片段可能同时命中。耗时来自服务端，未记录的步骤不估算。</small>
  </div>
}
