import {useMemo,useState} from 'react'
import {BookOpen, ChartNoAxesColumn, GitFork, LoaderCircle, Pencil, RefreshCw, ThumbsDown, ThumbsUp, NotebookText} from 'lucide-react'
import {Emblem} from './Artwork'
import {CopyButton,Markdown} from './Markdown'
import {duration} from './Trace'
import {api,message,type Turn,type Result,type Feedback} from './api'

export type Display={result:Result;index?:number;analysis?:boolean;flow?:boolean}
const modes={cloud:'DeepSeek 回答',offline:'原文摘录',fallback:'原文回退',refused:'依据不足',clarify:'待补充信息',partial:'部分回答',memory:'记忆管理'}
type Props={
  turn:Turn; session:string; busy:boolean; inspect:(info:Display)=>void
  edit:()=>void; regenerate:()=>void; onFeedback:(f:Feedback)=>void
}

export function Answer({turn,session,busy,inspect,edit,regenerate,onFeedback}:Props){
  const {question,answer,result,done,error,compressing}=turn
  const [saving,setSaving]=useState(false)
  const [hint,setHint]=useState('')
  const warning=done?.warning||result?.warning
  const verifier=done?.quality?.verifier
  const checked=verifier==='passed'?' · 核验通过':verifier==='repaired'?' · 已修正':''
  const memory=done?.memory
  const command=done?.mode==='memory'||result?.embedding==='无需检索'
  // 输入框变化和其他回答的流式增量无需重复解析历史长文本、表格和代码。
  const content=useMemo(()=>answer&&<Markdown text={answer} sources={result?.sources??[]}
    plain={command||done?.mode==='offline'||done?.mode==='fallback'}
    cite={index=>{if(result)inspect({result,index})}}/>,[answer,result,command,done?.mode,inspect])
  const ended=!!(done||error||turn.restoredQuery)
  const label=done?modes[done.mode]+checked+' · '+duration(done.elapsed_ms):
    error||turn.restoredQuery?'':compressing?'正在压缩历史对话…':!result?'正在检索…':
    turn.guarded?'正在核对依据与回答…':answer?'正在生成…':'正在整理资料…'

  async function rate(value:Feedback){
    if(!turn.id||busy||saving)return
    setSaving(true);setHint('')
    try{
      const path='memory/sessions/'+encodeURIComponent(session)+'/turns/'+encodeURIComponent(turn.id)
      const response=await api<{feedback:Feedback}>(path,{feedback:turn.feedback===value?null:value},'PATCH')
      onFeedback(response.feedback)
    }catch(e){setHint(message(e))}
    finally{setSaving(false)}
  }
  return <article className="turn">
    <div className="questionLine">
      {ended&&!command&&<button className="answerTool" type="button" disabled={busy}
        aria-label="编辑问题" title="编辑后作为新一轮发送" onClick={edit}><Pencil/></button>}
      <div className="question">{question}</div>
    </div>
    <div className="answerLogo row"><Emblem/>EduMind
      <small role="status">{turn.restoredQuery?'历史回答'+(label?' · ':''):''}{label}</small>
    </div>
    <div className="answer">
      {content}
      {!answer&&!ended&&<LoaderCircle className="spin"/>}
    </div>
    {warning&&<p className="warn">{warning}</p>}
    {memory?.warning&&memory.warning!==warning&&<p className="warn">{memory.warning}</p>}
    {error&&<p className="warn">{error}</p>}
    {hint&&<p role="alert" className="warn">{hint}</p>}
    {turn.restoredQuery&&!result&&<small className="noReplay">这轮历史未保留检索详情，原文编号无法展开。</small>}
    {memory?.summarized&&<div className="summarySaved" role="status"><NotebookText/>
      已更新历史摘要{memory.compressed_tokens!=null&&'，近期原文减少约 '+memory.compressed_tokens.toLocaleString()+' Token'}</div>}
    <div className="answerFoot">
      {result&&!command&&<div className="row chips">
        {result.trace&&<button className="routeButton" aria-label="查看执行链路" onClick={()=>inspect({result,flow:true})}><GitFork/>执行链路</button>}
        <button onClick={()=>inspect({result})}><BookOpen/>{result.sources.length} 条参考原文</button>
        <button onClick={()=>inspect({result,analysis:true})} aria-label="检索详情与 Prompt" title="检索详情与 Prompt"><ChartNoAxesColumn/>检索详情<span>与 Prompt</span></button>
      </div>}
      {ended&&!command&&<div className="answerTools">
        {answer&&<CopyButton text={answer}/>}
        <button type="button" title="重新生成，保留原回答" aria-label="重新生成" disabled={busy} onClick={regenerate}><RefreshCw/></button>
        {turn.id&&<>
          <button type="button" title="有帮助" aria-label="有帮助" aria-pressed={turn.feedback==='up'} disabled={saving||busy} onClick={()=>rate('up')}><ThumbsUp/></button>
          <button type="button" title="没有帮助" aria-label="没有帮助" aria-pressed={turn.feedback==='down'} disabled={saving||busy} onClick={()=>rate('down')}><ThumbsDown/></button>
        </>}
      </div>}
    </div>
  </article>
}
