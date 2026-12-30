import './styles.css'
import {useState, useRef, useEffect} from 'react'
import {createRoot} from 'react-dom/client'
import {LibraryBig, FlaskConical, PanelLeft, ArrowUp, ArrowUpRight, Plus,
  GraduationCap, MonitorSmartphone, Tickets, Layers, Square, UserRound, ChevronRight, RefreshCw,
  MessagesSquare, LoaderCircle, Brain, Pencil, X } from 'lucide-react'
import {api,stream,message,defaultHybrid,hybridOptions,type Preferences,type Turn,type Status,type Feedback} from './api'
import {Dialog, Library, Laboratory, Inspect, TopK, methods, RetrievalSettings} from './Panels'
import {Answer,type Display} from './Answer'
import {HistoryList,MemoryBar,MemoryManager,useChatHistory,hasSavedSession} from './Memory'
import {Illustration,Emblem} from './Artwork'
import './answers.css'

const nav=[{title:'知识问答',icon:MessagesSquare},{title:'知识库',icon:LibraryBig},{title:'检索实验',icon:FlaskConical}]
const examples=[
  {title:'课程权益',text:'数学年卡和半年卡有什么区别？',icon:Tickets},
  {title:'查找知识点',text:'哪一节讲了四分之一？',icon:GraduationCap},
  {title:'使用帮助',text:'学习机和手机可以同时看课吗？',icon:MonitorSmartphone}
]
// 只恢复当前标签页的检索方式、Top-K 和模型回答开关。云端改写、核验仍由用户手动开启。
function initialPreferences():Preferences{
  const defaults:Preferences={method:'hybrid',top_k:3,generate:true}
  try{
    const data=JSON.parse(sessionStorage.getItem('edumind:question-settings')||'{}')
    if(Object.hasOwn(methods,data.method)&&Number.isInteger(data.top_k)&&data.top_k>=1&&data.top_k<=10)
      return {method:data.method,top_k:data.top_k,generate:data.generate!==false}
  }catch{/* 无痕窗口可能禁止使用 storage。 */}
  return defaults
}

function App(){
  const [status,setStatus]=useState<Status>()
  const [failure,setFailure]=useState('')
  const [section,setSection]=useState(0)
  const [sidebar,setSidebar]=useState(window.innerWidth>850)
  const {chats,setChats,current,setCurrent,selected,pending,listError,readError,retry}=useChatHistory(status)
  const [memoryOpen,setMemoryOpen]=useState(false)
  const [draft,setDraft]=useState('')
  const [editing,setEditing]=useState<string>()
  const [small,setSmall]=useState(window.innerWidth<=660)
  const [revision,setRevision]=useState(0)
  const [running,setRunning]=useState<string>()
  const [display,setDisplay]=useState<Display>()
  const [account,setAccount]=useState(false)
  const [password,setPassword]=useState('')
  const [authError,setAuthError]=useState('')
  const [prefs,setPrefs]=useState<Preferences>(initialPreferences)
  useEffect(()=>{
    try{sessionStorage.setItem('edumind:question-settings',JSON.stringify(prefs))}catch{/* 禁用存储时仍可使用当前选择。 */}
  },[prefs])
  useEffect(()=>{
    const m=window.matchMedia('(max-width:660px)')
    const change=()=>setSmall(m.matches)
    m.addEventListener('change',change)
    return ()=>m.removeEventListener('change',change)
  },[])
  const [options,setOptions]=useState(defaultHybrid)
  const [guard,setGuard]=useState(false)
  const enabled=hybridOptions(options,status,prefs.method)
  const input=useRef<HTMLTextAreaElement>(null)
  const scroll=useRef<HTMLDivElement>(null)
  const stop=useRef<AbortController|null>(null)
  const pin=useRef(true)
  // 详情窗口可能早于 done 打开。按本轮检索对象读取最新核验信息，避免展示另一轮的结论。
  const inspected=display&&selected?.turns?.find(t=>t.result===display.result)
  // 单独的“请记住”、拒答和中断不会建立 Redis 会话，避免读取一个尚未保存的编号。
  const persisted=hasSavedSession(selected)
  const chat=status?.mode==='cloud'
  const canGuard=chat&&status?.guard_available===true
  const guarded=canGuard&&prefs.generate&&guard
  const vector=status?.cloud_embedding
  const modeLabel=!status?'连接中':vector?(chat?'阿里云 + DeepSeek':'阿里云向量'):(chat?'DeepSeek 对话':'本地模式')
  function libraryChanged(){
    setRevision(n=>n+1)
    refresh()
  }
  function refresh(){
    api<Status>('status').then(s=>{
      setStatus(s);setFailure('')
      if(!s.guard_available||s.mode!=='cloud')setGuard(false)
    }).catch(e=>setFailure(message(e)))
  }
  useEffect(refresh,[])
  useEffect(()=>{
    const area=input.current
    if(area){area.style.height='auto';area.style.height=Math.min(156,Math.max(54,area.scrollHeight))+'px'}
  },[draft,section])
  useEffect(()=>{
    if(pin.current&&scroll.current)scroll.current.scrollTop=scroll.current.scrollHeight
  },[selected,section])
  useEffect(()=>{
    const m=window.matchMedia('(max-width:850px)')
    const change=()=>setSidebar(!m.matches)
    m.addEventListener('change',change)
    return ()=>m.removeEventListener('change',change)
  },[])
  function choose(i:number){
    setSection(i);pin.current=true
    if(window.innerWidth<=850)setSidebar(false)
  }
  function newChat(id?:string){
    choose(0);setDraft('');setEditing(undefined);setCurrent(id)
    requestAnimationFrame(()=>{if(id==null&&window.innerWidth>850)input.current?.focus()})
  }
  function showAccount(){setAuthError('');setPassword('');setAccount(true)}
  async function auth(){
    if(running) return
    try {
      const s=await api<Status>(status?.admin?'logout':'login',status?.admin?{}:{password})
      // 身份切换同时销毁现有查看器及问答历史，避免访客看到管理资料。
      setChats([]);setDisplay(undefined);setMemoryOpen(false);setPassword('');setAccount(false);setStatus(s);setOptions(defaultHybrid);setGuard(false);newChat()
    }catch(e){setAuthError(message(e))}
  }
  function startEdit(text:string){
    setEditing(previous=>previous??draft)
    setDraft(text)
    requestAnimationFrame(()=>{input.current?.focus();input.current?.select()})
  }
  function rate(sid:string,turn:Turn,feedback:Feedback){
    setChats(all=>all.map(c=>c.id!==sid?c:{...c,turns:c.turns?.map(
      t=>t.id===turn.id?{...t,feedback}:t)}))
  }
  async function ask(query:string,keepDraft=false){
    const q=query.trim()
    if(!q||stop.current||!status||pending)return
    const before=selected?.turns??[]
    const previous=before.slice().reverse().find(t=>!t.error)
    // 会话 ID 保持不变，每次发送另建请求 ID。由服务器验证会话归属。
    const id=current??(status.memory_available?crypto.randomUUID():String(Date.now()))
    const ids=status.memory_available?{session_id:id,request_id:crypto.randomUUID(),progress:true}:{}
    const controller=new AbortController()
    stop.current=controller;pin.current=true
    let latest:Turn={question:q,answer:''}
    if(!keepDraft){setDraft('');setEditing(undefined)}
    setRunning(id);setCurrent(id)
    // 保留请求发起时的会话编号，流式响应不会串到用户新打开的会话。
    function update(turn:Turn){
      latest=turn
      setChats(old=>{
        const prev=old.find(c=>c.id===id)
        // 新会话首次真正入库时，标题以第一轮被保存的提问为准。
        const title=turn.done?.memory?.turn_id&&!hasSavedSession(selected)?Array.from(q).slice(0,42).join(''):prev?.title||q
        const saved=(prev?.turns??before).slice(0,before.length)
        // 压缩后旧问答仍可在本页阅读，但服务端只接受保留原文的轮次反馈。
        const memory=turn.done?.memory
        if(memory?.summarized){
          let remaining=memory.recent_turns-(turn.id?1:0)
          for(let i=saved.length-1;i>=0;i--){
            if(!saved[i].id)continue
            if(remaining>0)remaining--
            else saved[i]={...saved[i],id:undefined}
          }
        }
        return [{id,title,turns:[...saved,turn],windowInfo:selected?.windowInfo},...old.filter(c=>c.id!==id)]
      })
    }
    update(latest)
    try {
      // 未开启时保留原客户端请求格式，检索实验不复用问答核验设置。
      // 开启会话后由服务端查有效历史，避免把拒答或“请记住”的内容重复提交。
      const prior=status.memory_available?undefined:(previous?.result?.query||previous?.restoredQuery||previous?.question)
      await stream(q,prior,{...prefs,...enabled,...ids,...(guarded?{guard:true as const}:{})},controller.signal,update)
    } catch(e){
      update({...latest,compressing:false,error:controller.signal.aborted?'已停止回答':message(e)})
    } finally{
      stop.current=null;setRunning(undefined)
    }
  }
  const otherBusy=!!running&&running!==current
  const tune=<>
    <TopK k={prefs.top_k} change={n=>setPrefs({...prefs,top_k:n})}/>
    {chat&&<label className="switch"><input type="checkbox" checked={prefs.generate} onChange={e=>{
      setPrefs({...prefs,generate:e.target.checked})
      if(!e.target.checked)setGuard(false)
    }}/>模型回答</label>}
  </>
  const composer=<form className="composer" onSubmit={e=>{e.preventDefault();void ask(draft)}}>
    {editing!==undefined&&<div className="editNotice"><Pencil/>编辑后将追加新一轮，原回答会保留。
      <button type="button" aria-label="取消编辑" onClick={()=>{setDraft(editing);setEditing(undefined)}}><X/></button></div>}
    {otherBusy&&<button type="button" className="otherBusy" onClick={()=>newChat(running)}>
      <LoaderCircle className="spin"/>另一条对话正在生成，点击返回</button>}
    <textarea rows={2} maxLength={1000} aria-label="输入问题" ref={input} value={draft}
      placeholder={selected?'继续提问…':'输入你的问题，例如「数学半年卡包含月度答疑吗？」'}
      onChange={e=>setDraft(e.target.value)} onKeyDown={e=>{
        if(e.key==='Enter'&&!e.shiftKey&&!e.nativeEvent.isComposing){
          e.preventDefault();void ask(draft)
        }
      }}/>
    <div className="row spread bar">
      <div className="row controls">
        <label className="pill active"><Layers/><select aria-label="检索方式" value={prefs.method} onChange={e=>setPrefs({...prefs,method:e.target.value as Preferences['method']})}>
          {Object.entries(methods).map(([key,val])=><option key={key} value={key}>{val}</option>)}
        </select></label>
        {!small&&tune}
        {(prefs.method==='hybrid'||canGuard||small)&&<RetrievalSettings status={status} options={enabled} busy={!!running} change={setOptions}
          compact={small?tune:undefined} hybrid={prefs.method==='hybrid'}
          guard={canGuard?{enabled:guarded,available:prefs.generate,change:setGuard}:undefined}/>}
      </div>
      {running&&!otherBusy?<button className="send" type="button" aria-label="停止回答" onClick={()=>stop.current?.abort()}><Square size={17}/></button>:
        <button className="send" aria-label="发送问题" disabled={!draft.trim()||!status||otherBusy}><ArrowUp/></button>}
    </div>
  </form>
  const who=status?.admin?'管理员':'访客'
  return <div className={'app '+(sidebar?'expanded':'')}>
    {sidebar&&<button className="scrim" aria-label="关闭菜单" onClick={()=>setSidebar(false)}/>}
    <aside>
      <div className="brand row"><Emblem/>EduMind</div>
      <button className="new" onClick={()=>newChat()}><Plus/>新建对话</button>
      <nav>{nav.map(({title,icon:Icon},i)=><button key={title} className={i===section?'selected':''} onClick={()=>choose(i)}><Icon/>{title}</button>)}</nav>
      <HistoryList key={String(status?.admin)} chats={chats} setChats={setChats} current={current} active={!section}
        open={newChat} running={running} available={!!status?.memory_available} listError={listError} retry={retry}/>
      <button className="account" disabled={!status} onClick={showAccount}><span className="avatar"><UserRound/></span><div>{status?.admin_enabled?who:'本地工作区'}<small>{status?.admin_enabled?'身份管理':who}</small></div><ChevronRight/></button>
    </aside>
    <main>
      <header className="row spread">
        <div className="row"><button className="icon" aria-label="切换侧栏" onClick={()=>setSidebar(!sidebar)}><PanelLeft/></button><span className="crumb">{nav[section].title}</span></div>
        <div className="row workspaceTools">
          {!section&&status?.memory_available&&<button className="memoryButton" aria-label="记忆管理" title="记忆管理"
            disabled={!!running} onClick={()=>setMemoryOpen(true)}><Brain/><span>记忆管理</span></button>}
          <button className="mode" onClick={showAccount} disabled={!status}><span/>{modeLabel}</button>
        </div>
      </header>
      {failure&&<div className="warn row">{failure}<button className="textButton" onClick={refresh}><RefreshCw/>重新连接</button></div>}
      {!section&&(!selected?<div className="start"><section>
        <Illustration/>
        <h1>今天，想了解<span>什么？</span></h1>
        <p>从课程资料中寻找答案，每条引用都能回到原文。</p>
        {composer}
        <div className="examples">{examples.map(({icon:Icon,title,text})=><button key={title} disabled={!!running||!status} onClick={()=>ask(text)}>
          <span className="row"><i><Icon/></i>{title}<ArrowUpRight/></span>{text}
        </button>)}</div>
        {running&&<button className="textButton" onClick={()=>newChat(running)}>返回正在生成的对话</button>}
      </section></div>:pending?<div className="start"><section role="status">
        {readError?<><p>{readError}</p><button className="primary" onClick={retry}>重试</button>
          <button className="textButton" onClick={()=>newChat()}>新建对话</button></>:<LoaderCircle className="spin"/>}
      </section></div>:<>
        <div className="feed" ref={scroll} onScroll={e=>{const el=e.currentTarget;pin.current=el.scrollHeight-el.scrollTop-el.clientHeight<90}}>
          <div className="inner">{selected.turns?.map((t,i)=>
            <Answer key={selected.id+':'+i} turn={t} session={selected.id} busy={!!running}
              inspect={setDisplay} edit={()=>startEdit(t.question)} regenerate={()=>ask(t.question,true)}
              onFeedback={feedback=>rate(selected.id,t,feedback)}/>
          )}</div>
        </div>
        <div className="bottom inner">
          {status?.memory_available&&<MemoryBar chat={selected} open={()=>setMemoryOpen(true)} busy={!!running}/>}
          {composer}
        </div>
      </>)}
      {!section&&<footer>{chat&&prefs.generate?(status?.memory_available
        ?'问题、相关原文和必要的对话记忆会发给 DeepSeek。请勿输入敏感信息。'
        :'问题和命中片段将发给 DeepSeek，请核对引用原文。'):'仅展示相关原文，片段可能无法完整回答问题。'}
        {guarded&&' 已开启回答核验，核验完成后展示答案。'}
        {vector&&prefs.method!=='bm25'&&' 阿里云负责向量化。'}
        {enabled.rewrite_llm&&' 已开启 DeepSeek 问题改写。'}{enabled.rerank&&' 已开启阿里云精排。'}</footer>}
      {section===1&&status&&<Library status={status} refresh={libraryChanged} login={showAccount}/>}
      {status&&<div className="labHost" hidden={section!==2}><Laboratory key={String(status.admin)+revision} status={status}/></div>}
    </main>
    {memoryOpen&&<MemoryManager close={()=>setMemoryOpen(false)} sessionId={persisted?current:undefined}
      longAvailable={!!status?.long_memory_available} removeSession={()=>{
        setChats(old=>old.filter(c=>c.id!==current));setMemoryOpen(false);newChat()
      }}/>}
    {display&&<Dialog close={()=>setDisplay(undefined)} title="RAG 执行记录"><Inspect {...display} turn={inspected}
      guarded={inspected?.guarded} quality={inspected?.done?.quality} memory={inspected?.done?.memory}/></Dialog>}
    {account&&status&&<Dialog title="工作区与模型" close={()=>{setAccount(false);setPassword('')}}>
      <p>{who}　{status.documents} 份资料，{status.chunks} 个片段</p>
      <p>向量模型　{vector?'阿里云 '+status.embedding:status.embedding}</p>
      <p>对话模型　{chat?'DeepSeek '+status.model:'未启用，展示原文摘录'}</p>
      {vector&&<p>导入和启动时，阿里云会为未缓存的文档片段生成向量。向量检索时只需为问题生成向量。{chat&&'关闭「模型回答」不影响向量检索。'}</p>}
      {chat&&<p>开启「模型回答」后，问题和命中片段会发给 DeepSeek。可在提问框中关闭。</p>}
      {canGuard&&<p>问答页「检索设置」可开启回答核验。DeepSeek 会额外检查问题、必要的上轮问题、候选原文和回答草稿，可能增加费用和等待时间。</p>}
      {(status.rewrite_available||status.rerank_available)&&<p>混合检索可在「检索设置」单独启用云端改写或精排。这些调用独立于「模型回答」，可能产生费用。</p>}
      {(!chat||!vector)&&<p>在项目 .env 中按需配置，保存后重启服务。
        {!vector&&<><br/>阿里云向量化需填写 DASHSCOPE_API_KEY 并设置 CLOUD_EMBEDDING=true。</>}
        {!chat&&<><br/>DeepSeek 对话需填写 DEEPSEEK_API_KEY。</>}
      </p>}
      <p>{status.memory_available?'本浏览器按身份保存近期问答和摘要，24 小时无活动后过期。可在问答页的「记忆管理」中查看和删除。':'对话只保留在当前页面，刷新或切换身份后清空。'}</p>
      {status.admin_enabled?<form onSubmit={e=>{e.preventDefault();void auth()}}>
        {!status.admin&&<input type="password" autoComplete="current-password" required placeholder="管理员密码" value={password} onChange={e=>setPassword(e.target.value)}/>}
        <p><button className="primary" disabled={!!running}>{running?'请先等待回答结束':status.admin?'退出管理身份':'登录管理员'}</button></p>
        {authError&&<p className="warn">{authError}</p>}
      </form>:<p>管理密码未启用，仅适合个人在本机使用。</p>}
    </Dialog>}
  </div>
}

createRoot(document.getElementById('root')!).render(<App/>)
