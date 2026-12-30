import {createLowlight} from 'lowlight'
import javascript from 'highlight.js/lib/languages/javascript'
import typescript from 'highlight.js/lib/languages/typescript'
import python from 'highlight.js/lib/languages/python'
import sql from 'highlight.js/lib/languages/sql'
import json from 'highlight.js/lib/languages/json'
import bash from 'highlight.js/lib/languages/bash'
import java from 'highlight.js/lib/languages/java'
import cpp from 'highlight.js/lib/languages/cpp'
import css from 'highlight.js/lib/languages/css'
import xml from 'highlight.js/lib/languages/xml'
import type {ReactNode} from 'react'
import type {RootContent} from 'hast'

// 按需加载常用语言。仅保留高亮器生成的文本和 span 类名，不拼接 HTML。
const highlighter=createLowlight({javascript,typescript,python,sql,json,bash,java,cpp,css,xml})
function paint(nodes:RootContent[]):ReactNode{
  return nodes.map((node,i)=>{
    if(node.type==='text')return node.value
    if(node.type!=='element')return null
    const classes=node.properties.className
    return <span key={i} className={Array.isArray(classes)?classes.join(' '):undefined}>{paint(node.children)}</span>
  })
}
export default function Highlight({lang,text}:{lang:string;text:string}){
  try{return highlighter.registered(lang)?paint(highlighter.highlight(lang,text).children):text}
  catch{return text}
}
