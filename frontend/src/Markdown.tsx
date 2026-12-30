import {Fragment,lazy,Suspense,useState,type ReactNode} from 'react'
import {Check,Copy} from 'lucide-react'
import {marked,type Token,type Tokens} from 'marked'
import type {Source} from './api'

const Highlight = lazy(()=>import('./Highlight'))

export function CopyButton({text,code=false}:{text:string;code?:boolean}) {
  const [state,setState]=useState<'ok'|'failed'>()
  const label=code?'复制代码':'复制回答'
  async function copy(){
    try{await navigator.clipboard.writeText(text);setState('ok')}
    catch{setState('failed')}
    window.setTimeout(()=>setState(undefined),2100)
  }
  return <button type="button" title={label} aria-label={label} onClick={copy}>
    {state==='ok'?<Check/>:<Copy/>}
    {state?<span role="status">{state==='ok'?'已复制':'请手动复制'}</span>:code?'复制':null}
  </button>
}

// 只使用词法分析器。所有模型内容都作为 React 文本节点，禁止渲染原始 HTML 或远程图片。
// 仅识别普通文字里的有效引用，代码、链接及缺失来源的编号按原样保留。
export function Markdown({text,sources,cite,plain=false}:{
  text:string;sources:Source[];cite:(i:number)=>void;plain?:boolean
}){
  function refs(value:string) {
    return value.split(/(\[\d+\])/g).map((part,i)=>{
      const n=Number(part.slice(1,-1))-1
      const ref=sources[n]
      return i%2&&ref?<button type="button" className="cite" key={i} title={ref.name}
        aria-label={'查看引用 '+(n+1)+' '+ref.name} onClick={()=>cite(n)}>{part}</button>:part
    })
  }
  function cells(row:Tokens.TableCell[],key:number){
    return <tr key={key}>{row.map((c,i)=>{
      const Cell=c.header?'th':'td'
      return <Cell key={i} style={{textAlign:c.align??'left'}}>{render(c.tokens)}</Cell>
    })}</tr>
  }
  function node(t:Token):ReactNode{
    switch(t.type){
      case 'space': case 'def':return null
      case 'heading':return t.depth<=2?<h3>{render(t.tokens)}</h3>:<h4>{render(t.tokens)}</h4>
      case 'paragraph':return <p>{render(t.tokens)}</p>
      case 'strong':return <strong>{render(t.tokens)}</strong>
      case 'em':return <em>{render(t.tokens)}</em>
      case 'del':return <del>{render(t.tokens)}</del>
      case 'blockquote':return <blockquote>{render(t.tokens)}</blockquote>
      case 'br':return <br/>
      case 'hr':return <hr/>
      case 'text':return t.tokens?.length?render(t.tokens):refs(t.text)
      case 'escape':return t.text
      case 'codespan':return <code>{t.text}</code>
      case 'code':{
        const lang=t.lang?.trim().split(/\s+/)[0].toLowerCase()
        return <div className="codeBlock">
          <div className="row spread"><span>{lang||'代码'}</span><CopyButton code text={t.text}/></div>
          <pre><code><Suspense fallback={t.text}>{lang?<Highlight text={t.text} lang={lang}/>:t.text}</Suspense></code></pre>
        </div>
      }
      case 'list':{
        const items=t.items.map((item:Tokens.ListItem,i:number)=><li key={i}>
          {item.task?(item.checked?'☑ ':'☐ '):''}{render(item.tokens)}</li>)
        return t.ordered?<ol start={t.start||1}>{items}</ol>:<ul>{items}</ul>
      }
      case 'table':return <div className="answerGrid" tabIndex={0}><table>
        <thead>{cells(t.header,0)}</thead><tbody>{t.rows.map(cells)}</tbody>
      </table></div>
      case 'link':return /^https?:\/\//i.test(t.href)
        ?<a target="_blank" rel="noopener noreferrer nofollow" href={t.href}>{t.text}</a>:t.text
      default:return t.raw
    }
  }
  function render(tokens:Token[]=[]):ReactNode{
    return tokens.map((t,i)=><Fragment key={i}>{node(t)}</Fragment>)
  }
  if(plain)return <>{refs(text)}</>
  try{return <div className="prose">{render(marked.lexer(text,{gfm:true,breaks:true}))}</div>}
  catch{return <>{refs(text)}</>}
}
