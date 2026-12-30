// 所有 API 走同源，密钥只由 Python 服务读取，浏览器不直接访问模型。
export type Method = 'hybrid' | 'bm25' | 'vector'
export type Status = {
  // mode 只表示对话配置；关闭对话时，向量检索仍可能调用阿里云。
  mode: 'offline' | 'cloud'; model: string; embedding: string; cloud_embedding: boolean
  rewrite_available?:boolean; rerank_available?:boolean; guard_available?:boolean
  memory_available?:boolean; long_memory_available?:boolean
  document_store?:'mysql'|'file'
  admin: boolean; admin_enabled: boolean; documents: number; chunks: number
}
export type Doc = {
  index_warning?:string
  id: string; name: string; updated_at: string; access: 'public'|'admin'
  active: boolean; version: number; chunks: number
}
export type Chunk = {id: string; title: string; text: string; location: string}
export type Detail = {document: Doc; chunks: Chunk[]}
export type Source = Chunk & {document_id: string; name: string; version: number; score: number; rerank_score?:number}
export type Result = {
  query: string; sources: Source[]; prompt: string; method: string
  elapsed_ms: number; warning?: string; embedding: string
  trace?: {
    document_store:'mysql'|'file'; query_cache:'hit'|'miss'|'bypass'|'error'
    vector_store:'qdrant'|'local'|'tfidf'|'none'; indexed_points:number
    hierarchy?:boolean; parents?:number; segments?:number
    recovery_probes?:string[]; recovery_hits?:number
    keyword_ms?:number; keyword_hits?:number; vector_ms?:number; vector_hits?:number
    fusion_ms?:number; fusion_hits?:number; parent_ms?:number; parent_rows?:number
    embedding_ms?:number; memory_ms?:number; prompt_ms?:number; rule_ms?:number
    index_fallback?:boolean
    rewrite_reason?:string; rerank_reason?:string
    rewrite_status?:'off'|'rules'|'deepseek'|'fallback'|'skipped'; probes?:string[]; rewrite_ms?:number
    rerank_status?:'off'|'qwen3-rerank'|'fallback'|'skipped'; candidates?:number; rerank_ms?:number
    rerank_cache?:'hit'|'miss'|'error'|'bypass'; rerank_calls?:number
  }
}
export type Quality = {
  decision:'answer'|'partial'|'clarify'|'refuse'|'fallback'
  evidence:'sufficient'|'partial'|'insufficient'|'ambiguous'|'empty'|'error'
  verifier:'passed'|'repaired'|'blocked'|'skipped'|'error'
  reason:string; evidence_ms:number; verify_ms:number; used_ids:number[]; unsupported:number
  generation_prompt?:string; draft_ms?:number; calls?:number
}
export type WindowInfo = {tokens:number; budget?:number|null; summary_count?:number|null; compressed_tokens?:number|null}
export type MemoryTrace = {
  recent_turns:number; summarized:boolean; recalled:number; saved:number; warning?:string
  turn_id?:string; read_ms?:number; compression_ms?:number
} & WindowInfo
export type Finished = {type:'done'; mode:'cloud'|'refused'|'offline'|'fallback'|'clarify'|'partial'|'memory'; elapsed_ms:number; generation_ms?:number; warning?:string; quality?:Quality; memory?:MemoryTrace}
export type Feedback = 'up'|'down'|null
export type Turn = {
  id?:string; question:string; answer:string; result?:Result; done?:Finished; error?:string
  guarded?:boolean; restoredQuery?:string; compressing?:boolean; feedback?:Feedback
}
export type Comparison = Record<Method, Result>
// 最近对话先加载标题，选中后才取尚未压缩的问答。旧记录没有可回放的检索详情。
export type Chat = {id:string; title:string; turns?:Turn[]; windowInfo?:WindowInfo}
export type SessionTitle = {session_id:string; title:string; updated_at:string}
export type SessionData = {
  session_id:string; summary:string
  turns:{id:string; question:string; answer:string; query:string; result?:Result|null; done?:Finished|null; feedback?:Feedback}[]
} & WindowInfo
export type MemoryItem = {id:string; type:string; content:string; updated_at:string; source_session_id:string}
type ChatRequest = Preferences & HybridOptions & {guard?:true; session_id?:string; request_id?:string; progress?:boolean}
export type Preferences = {method:Method; top_k:number; generate:boolean}
export type HybridOptions = {hierarchy:boolean; rewrite_llm:boolean; rerank:boolean}
export const defaultHybrid:HybridOptions = {hierarchy:true, rewrite_llm:false, rerank:true}

// 两页共用相同的请求约束。切换算法或服务不可用时，不沿用之前勾选的云调用。
export function hybridOptions(options:HybridOptions, status?:Status, method:Method='hybrid'){
  const active = method==='hybrid'
  const rerank = active && !!status?.rerank_available && options.rerank
  return {
    hierarchy:active && options.hierarchy,
    rewrite_llm:active && !!status?.rewrite_available && options.rewrite_llm,
    rerank,
    // 两个页面只在 Docker 模式且精排生效时请求分数复用。
    ...(rerank && status?.document_store==='mysql' ? {cache_rerank:true} : {}),
  }
}

async function request(path:string, init?:RequestInit) {
  const res = await fetch('/api/'+path, {cache:'no-store', ...init})
  if (!res.ok) {
    const info = await res.json().catch(() => null)
    const msg = typeof info?.detail === 'string' ? info.detail : '请求失败（'+res.status+'），请检查输入或登录状态。'
    throw new Error(msg)
  }
  return res
}

export async function api<T>(path:string, data?:unknown, method?:string):Promise<T> {
  const form = data instanceof FormData
  return (await request(path,{
    method: method || (data === undefined ? 'GET' : 'POST'),
    headers: form || data === undefined ? undefined : {'Content-Type':'application/json'},
    body: form ? data : JSON.stringify(data)
  })).json()
}

export function message(err:unknown){
  return err instanceof Error && !(err instanceof TypeError) ? err.message : '无法连接服务，请确认 main.py 正在运行。'
}

// fetch 读取 POST 的 SSE 响应。网络分块不等于事件边界，必须保留末尾未收全的行。
export async function stream(question:string, previous:string|undefined, prefs:ChatRequest, signal:AbortSignal, update:(value:Turn)=>void) {
  const res=await request('ask',{
    method:'POST',headers:{'Content-Type':'application/json'},signal,
    body:JSON.stringify({question, previous_question:previous, ...prefs})
  })
  if(!res.body) throw new Error('没有收到响应内容')
  const reader=res.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer='', turn:Turn={question,answer:'',guarded:prefs.guard}
  try {
    for(;;){
      const read=await reader.read()
      buffer+=read.value ?? '\n'
      const lines=buffer.split(/\r?\n/)
      buffer=lines.pop()!
      for(const line of lines){
        if(!line.startsWith('data:')) continue
        const event=JSON.parse(line.slice(5))
        if(event.type==='error') throw new Error(event.message)
        if(event.type==='retrieval') turn={...turn,result:event}
        if(event.type==='delta') turn={...turn,answer:turn.answer+event.text}
        if(event.type==='compressing'){
          // 后端已完成回答，压缩阶段仍需保持流连接，等实际保存结果。
          turn={...turn,compressing:true}
          update(turn)
          continue
        }
        if(event.type==='done'){
          update({...turn,id:event.memory?.turn_id,compressing:false,done:event})
          return
        }
        // 核验模式等待最终决定再展示回答，检索结果仍可提前查看。
        if(!prefs.guard||event.type==='retrieval') update(turn)
      }
      if(read.done) throw new Error('回答中途断开，请重试。')
    }
  } finally {
    await reader.cancel().catch(()=>{})
  }
}
