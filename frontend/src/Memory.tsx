import {useEffect, useState, type Dispatch, type SetStateAction} from 'react'
import {createPortal} from 'react-dom'
import {Bookmark, Brain, ChevronRight, Clock3, Ellipsis, LoaderCircle, MessageCircle, MessageSquareText, NotebookText, RefreshCw, Search, Trash2, X} from 'lucide-react'
import {api,message,type Chat,type MemoryItem,type SessionData,type SessionTitle,type Status} from './api'
import {Dialog} from './Panels'
import './memory.css'

function readSession(id:string) {
  return api<SessionData>('memory/sessions/'+encodeURIComponent(id)).then(session=>{
    if(session.session_id!==id) throw new Error('对话编号不一致，请重新加载。')
    return session
  })
}

// 所有持久数据只从同源接口读取，用户所属范围由服务端 Cookie 确定。
// 只恢复用户点开的会话，刷新后默认仍可直接开始新对话。
export function useChatHistory(status?:Status) {
  const [chats,setChats]=useState<Chat[]>([])
  const [current,setCurrent]=useState<string>()
  const [listError,setListError]=useState('')
  const [readError,setReadError]=useState('')
  const [reload,setReload]=useState(0)
  const selected=chats.find(c=>c.id===current)
  const pending=selected&&!selected.turns?selected.id:undefined
  useEffect(()=>{
    if(!status?.memory_available)return
    let active=true
    setListError('')
    api<SessionTitle[]>('memory/sessions').then(rows=>{
      if(!active)return
      // 慢请求可能在用户开始新对话之后才返回。保留本页已创建的记录和正在输出的回答。
      setChats(old=>{
        const known=new Set(old.map(c=>c.id))
        return [...old,...rows.filter(r=>!known.has(r.session_id)).map(r=>({id:r.session_id,title:r.title}))]
      })
    }).catch(e=>{if(active)setListError(message(e))})
    return ()=>{active=false}
  },[status?.admin,status?.memory_available,reload])

  useEffect(()=>{
    setReadError('')
    if(!pending)return
    let active=true
    readSession(pending).then(session=>{
      if(!active)return
      // 旧会话只有问答。没有保存检索详情时，不重新检索来冒充当时的引用。
      const turns=session.turns.map(t=>({
        id:t.id,question:t.question,answer:t.answer,restoredQuery:t.query||t.question,
        result:t.result??undefined,done:t.done??undefined,feedback:t.feedback,
        guarded:!!t.done?.quality,
      }))
      const {budget,summary_count,tokens,compressed_tokens}=session
      setChats(old=>old.map(c=>c.id===pending?{...c,turns,windowInfo:{budget,summary_count,tokens,compressed_tokens}}:c))
    }).catch(e=>{if(active)setReadError(message(e))})
    // 切换会话或身份后，过期的响应不能覆盖新页面。
    return ()=>{active=false}
  },[pending,reload])

  return {chats,setChats,current,setCurrent,selected,pending,listError,readError,retry:()=>setReload(n=>n+1)}
}

// 服务端的标题列表和成功恢复的会话一定已保存。拒答、记忆指令等可能只在本页出现。
export function hasSavedSession(chat?:Chat){
  return !!chat&&(!chat.turns||!!chat.windowInfo||chat.turns.some(t=>{
    const stats=t.done?.memory
    return t.restoredQuery||stats?.turn_id||stats?.summarized||(stats?.recent_turns??0)>0
  }))
}

type HistoryProps={
  chats:Chat[];setChats:Dispatch<SetStateAction<Chat[]>>;current?:string;active:boolean
  open:(id?:string)=>void;running?:string;available:boolean;listError:string;retry:()=>void
}

export function HistoryList({chats,setChats,current,active,open,running,available,listError,retry}:HistoryProps){
  const [query,setQuery]=useState('')
  const [editing,setEditing]=useState<string>()
  const chat=chats.find(c=>c.id===editing)
  const needle=query.trim().toLowerCase()
  const matches=chats.filter(c=>c.title.toLowerCase().includes(needle))

  function edited(id:string,title?:string){
    setEditing(undefined)
    if(title){
      setChats(old=>old.map(c=>c.id===id?{...c,title}:c))
      setQuery('')
    }else{
      setChats(old=>old.filter(c=>c.id!==id))
      if(current===id)open()
      if(chats.length===1)setQuery('')
    }
  }

  return <>
    <div className="historyTop row chatHistoryHeading"><Clock3/>最近对话</div>
    {(chats.length>0||query)&&<div className="chatSearch">
      <Search/>
      <input aria-label="搜索对话标题" placeholder="搜索对话标题" value={query} onChange={e=>setQuery(e.target.value)}
        onKeyDown={e=>{if(e.key==='Escape')setQuery('')}}/>
      {query&&<button type="button" aria-label="清空搜索" onClick={()=>setQuery('')}><X/></button>}
    </div>}
    <div className="history chatHistory">
      {matches.map(c=>{
        const chosen=active&&c.id===current
        return <div key={c.id} className={'chatRow'+(chosen?' selected':'')}>
          <button className="chatOpen" type="button" title={c.title} aria-current={chosen?'true':undefined}
            onClick={()=>open(c.id)}><MessageCircle/><span>{c.title}</span></button>
          <button className="chatMore" type="button" aria-label="对话操作" aria-description={c.title} aria-haspopup="dialog"
            title="重命名或删除对话" disabled={!!running} onClick={()=>setEditing(c.id)}><Ellipsis/></button>
        </div>
      })}
      {listError?<button title={listError} onClick={retry}><RefreshCw/>重新加载历史</button>:
        !matches.length&&<small>{needle?'没有匹配的对话':'暂无对话记录'}</small>}
    </div>
    {chat&&createPortal(<EditChat chat={chat} saved={available&&hasSavedSession(chat)}
      close={()=>setEditing(undefined)} edited={title=>edited(chat.id,title)}/>,document.body)}
  </>
}

function EditChat({chat,saved,close,edited}:{
  chat:Chat;saved:boolean;close:()=>void;edited:(title?:string)=>void
}){
  const [title,setTitle]=useState(chat.title)
  const [confirm,setConfirm]=useState(false)
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  const name=title.trim()
  const valid=name.length>0&&Array.from(name).length<=42&&!/[\r\n]/.test(name)&&name!==chat.title
  async function update(remove:boolean){
    if(busy||(!remove&&!valid))return
    setBusy(true);setError('')
    try{
      const path='memory/sessions/'+encodeURIComponent(chat.id)
      // 仅本页展示的临时对话没有后台记录，管理它们不发起不存在的会话请求。
      if(!saved)edited(remove?undefined:name)
      else if(remove){
        await api(path,undefined,'DELETE')
        edited()
      }else{
        const reply=await api<{title:string}>(path,{title:name},'PATCH')
        edited(reply.title)
      }
    }catch(e){setError(message(e))}
    finally{setBusy(false)}
  }
  return <Dialog title={confirm?'删除这条对话？':'管理对话'} close={()=>{if(!busy)close()}}>
    <div className="chatManage">
      {confirm?<>
        <b>{chat.title}</b>
        <p>{saved?'近期问答和摘要会一并删除，长期记忆会保留。':'将从本页面移除这条临时对话。'}删除后无法恢复。</p>
        <div className="chatManageActions">
          <button className="subtle" disabled={busy} onClick={()=>{setConfirm(false);setError('')}}>取消</button>
          <button className="primary chatDanger" disabled={busy} onClick={()=>update(true)}>{busy&&<LoaderCircle className="spin"/>}确认删除</button>
        </div>
      </>:<form onSubmit={e=>{e.preventDefault();void update(false)}}>
        <label>重命名对话<input value={title} onChange={e=>setTitle(e.target.value)} disabled={busy} placeholder="请输入对话标题"/></label>
        <small>{!saved&&'仅本页可见。'}标题长度 1–42 个字</small>
        <div className="chatManageActions">
          <button type="button" className="memForget" disabled={busy} onClick={()=>{setConfirm(true);setError('')}}><Trash2/>删除对话</button>
          <button className="primary" type="submit" disabled={!valid||busy}>{busy&&<LoaderCircle className="spin"/>}保存标题</button>
        </div>
      </form>}
      {error&&<p role="alert" className="warn">{error}</p>}
    </div>
  </Dialog>
}

const fmt=(value:number)=>value.toLocaleString('zh-CN')

// 触发条件与服务端 split_history 一致。保留实际占用数字，即使压缩未完成时暂存超过预算。
function UsageMeter({tokens,budget}:{tokens:number;budget:number}){
  const percent=tokens/budget*100
  return <span className={'memMeter'+(percent>=80?' memDue':'')} role="meter" aria-label="近期原文估算占用"
    aria-valuemin={0} aria-valuemax={budget} aria-valuenow={Math.min(tokens,budget)}
    aria-valuetext={'约 '+fmt(tokens)+' / '+fmt(budget)+' Token，80% 时尝试压缩'}>
    <span style={{width:Math.min(100,percent)+'%',minWidth:tokens>0?2:0}}/>
  </span>
}

// 发送后优先用本轮返回的统计。刷新时以会话接口为准，不累加旧消息中的统计或估算词数。
export function MemoryBar({chat,open,busy}:{chat?:Chat;open:()=>void;busy:boolean}){
  if(!chat?.turns)return null
  const live=chat.turns.slice().reverse().find(t=>!t.restoredQuery&&t.done?.memory)?.done?.memory
  const stats=live??chat.windowInfo
  if(!stats)return null
  // 单独的“请记住”只写偏好，不生成短期问答或会话。避免把空占用误读成偏好未保存。
  if(!hasSavedSession(chat))return live?.saved?<button className="memoryBar" type="button" disabled={busy} onClick={open}
    aria-label="查看对话记忆" aria-haspopup="dialog">
    <Bookmark/>本轮保存了 {live.saved} 条长期记忆<ChevronRight/>
  </button>:null
  const recent=live?.recent_turns??chat.turns.filter(t=>t.restoredQuery).length
  const {tokens,budget,summary_count}=stats
  return <button className="memoryBar" type="button" disabled={busy} onClick={open}
    aria-label="查看对话记忆" aria-haspopup="dialog">
    <Brain/>
    <span className="memoryBarTitle">近期 {recent} 轮</span>
    {budget!=null&&budget>0&&<UsageMeter tokens={tokens} budget={budget}/>}
    <span>约 {fmt(tokens)}{budget!=null&&budget>0&&' / '+fmt(budget)} Token</span>
    {!!summary_count&&<span className="memoryBarExtra">已压缩 {summary_count} 次</span>}
    {!!live?.recalled&&<span className="memoryBarExtra">取回 {live.recalled} 条偏好</span>}
    <ChevronRight/>
  </button>
}

function SessionMemory({session}:{session:SessionData}){
  const {budget,tokens,turns,summary,summary_count,compressed_tokens}=session
  return <>
    <div className="memBudget">
      <div className="memRow">
        <h3><MessageSquareText/>短期记忆</h3>
        <span>近期保留 {turns.length} 轮完整问答</span>
      </div>
      <div className="memAmount">
        约 <strong>{fmt(tokens)}</strong>{budget!=null&&budget>0&&' / '+fmt(budget)} Token
      </div>
      {budget!=null&&budget>0&&<>
        <UsageMeter tokens={tokens} budget={budget}/>
        <div className="memRow memLegend">
          <span>近期问答原文预算</span>
          <span>压缩阈值 80% · {fmt(Math.ceil(budget*4/5))} Token</span>
        </div>
      </>}
      <p>只估算近期问答的原文长度，不含摘要。模型实际用量另计。</p>
    </div>
    {turns.length>0&&<details className="memTurns">
      <summary>查看近期问答<ChevronRight/></summary>
      <ol>
        {turns.map(t=><li key={t.id}><b>{t.question}</b><p>{t.answer}</p></li>)}
      </ol>
    </details>}
    <div className="memSummary">
      <div className="memRow">
        <h3><NotebookText/>滚动摘要</h3>
        <span>{summary_count!=null&&'已压缩 '+summary_count+' 次'}
          {compressed_tokens!=null&&compressed_tokens>0&&
            (summary_count!=null?' · ':'')+'上次释放约 '+fmt(compressed_tokens)+' Token'}</span>
      </div>
      {summary?<p className="memText">{summary}</p>:
        <p>暂无摘要。开启模型回答后，近期问答达到阈值时会将较早的问答和已有摘要一起压缩。</p>}
    </div>
  </>
}

const categories:Record<string,string>={
  response_style:'回答风格',learning_preference:'学习偏好',interest:'兴趣',goal:'目标',background:'个人背景'
}

export function MemoryManager({close,sessionId,longAvailable,removeSession}:{
  close:()=>void;sessionId?:string;longAvailable:boolean;removeSession:()=>void
}){
  const [session,setSession]=useState<SessionData>()
  const [items,setItems]=useState<MemoryItem[]>()
  const [sessionError,setSessionError]=useState('')
  const [itemsError,setItemsError]=useState('')
  const [confirm,setConfirm]=useState('')
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  useEffect(()=>{
    let active=true
    setSession(undefined);setItems(undefined);setSessionError('');setItemsError('')
    setConfirm('');setError('')
    if(sessionId)readSession(sessionId).then(v=>{if(active)setSession(v)})
      .catch(e=>{if(active)setSessionError(message(e))})
    if(longAvailable)api<MemoryItem[]>('memory/items').then(v=>{if(active)setItems(v)})
      .catch(e=>{if(active)setItemsError(message(e))})
    return ()=>{active=false}
  },[sessionId,longAvailable])

  async function remove(target:string) {
    if(busy)return
    setBusy(true);setError('')
    try{
      await api('memory/'+target,undefined,'DELETE')
      if(target.startsWith('sessions/'))removeSession()
      else setItems(old=>old?.filter(i=>target!=='items'&&target!=='items/'+encodeURIComponent(i.id)))
      setConfirm('')
    }catch(e){setError(message(e))}
    finally{setBusy(false)}
  }

  function action(target:string,label:string) {
    return confirm===target?<div className="row memConfirm">
      <button type="button" disabled={busy} onClick={()=>setConfirm('')}>取消</button>
      <button type="button" className="memForget" disabled={busy} onClick={()=>remove(target)}>
        {busy?<LoaderCircle className="spin"/>:target==='items'?'确认清空':'确认删除'}
      </button>
    </div>:<button type="button" className="memForget" disabled={busy} onClick={()=>{setConfirm(target);setError('')}}>
      <Trash2/>{label}
    </button>
  }

  return <Dialog title="记忆管理" close={()=>{if(!busy)close()}}>
    <div className="memoryPanel memoryView">
      <div className="memRow memLifetime">
        <span><Clock3/>近期问答和摘要在停止对话 24 小时后过期</span>
        {sessionId&&action('sessions/'+encodeURIComponent(sessionId),'删除对话')}
      </div>
      {!sessionId?<div className="memEmpty">
        <h3><MessageSquareText/>短期记忆与滚动摘要</h3>
        <p>开始问答或打开一条已保存的对话，即可查看近期问答和摘要。</p>
      </div>:
        sessionError?<p className="warn">{sessionError}</p>:
        !session?<LoaderCircle className="spin"/>:<SessionMemory session={session}/>}
      {longAvailable&&<div className="memLong">
        <div className="memRow">
          <h3><Bookmark/>长期记忆{items&&<span>{items.length} 条</span>}</h3>
          {!!items?.length&&action('items','清空长期记忆')}
        </div>
        <p>新对话也能使用，同类偏好只保留最新一条。删除偏好后，原对话和历史提示词中的内容仍会保留。</p>
        {itemsError?<p className="warn">{itemsError}</p>:
          !items?<LoaderCircle className="spin"/>:!items.length?<div className="memLongEmpty">
            <small>暂无长期记忆</small>可以试试说“请记住，我喜欢用例子学习”。
          </div>:
          items.map(i=><div key={i.id} className="row memoryEntry">
            <div><small>{categories[i.type]??'其他'}</small><p>{i.content}</p></div>
            {action('items/'+encodeURIComponent(i.id),'删除')}
          </div>)}
      </div>}
      {error&&<p role="alert" className="warn">{error}</p>}
      <small className="memoryNote">仅限本浏览器的当前身份。拒答和中断的回答不计入近期问答。请勿输入隐私信息。<br/>
        生成摘要会按需调用 DeepSeek。{longAvailable&&'摘要时会筛选明确偏好，长期记忆的向量化会调用阿里云。'}</small>
    </div>
  </Dialog>
}
