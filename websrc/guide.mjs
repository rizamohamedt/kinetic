/** Render the four guide pages for offline use. All other source links open GitHub. */
import fs from 'node:fs'
import path from 'node:path'
import {fileURLToPath} from 'node:url'
import MarkdownIt from 'markdown-it'
import anchor from 'markdown-it-anchor'
import texmath from 'markdown-it-texmath'
import katex from 'katex'
const root=fileURLToPath(new URL('..', import.meta.url))
const repo='https://github.com/rizamohamedt/kinetic'
const hub='https://huggingface.co/collections/rizamohamed/kinetic-6b24057713635b33e9981ee6'
const pages = {'README.md':['guide','Guide'], 'docs/api.md':['api','API'],
               'docs/geometry.md':['geometry','Geometry'],'docs/dynamics.md':['dynamics','Dynamics']}
const local = new Set(['web/openapi.json','web/kinetic.png','web/replay.png'])
const read = p=>fs.readFileSync(path.join(root,p),'utf8')
const write = (p,s)=>fs.writeFileSync(path.join(root,'web',p),s)
const slug = s=>s.toLowerCase().replace(/[^\p{L}\p{N} _-]/gu,'').trim().replace(/\s+/g,'-')
const md = new MarkdownIt({html:true}).use(anchor,{slugify:slug}).use(texmath,{
 engine:katex,delimiters:'dollars',katexOptions:{output:'mathml', throwOnError:true,strict:'ignore',trust:false}
})
const renderFence = md.renderer.rules.fence
md.renderer.rules.fence = (tokens,i,opts,env,self) => {
 if(tokens[i].info.trim()!=='math')return renderFence(tokens,i,opts,env,self)
 return '<section class="equation">'+katex.renderToString(tokens[i].content,{output:'mathml',displayMode:true})+'</section>'
}
for(const [key, [file,name]] of Object.entries(pages)){
 function url(href){
   if(/^(#|https?:|mailto:|\/)/.test(href))return href
   const [target,id] = href.split('#')
   const src=path.posix.normalize(path.posix.join(path.posix.dirname(key),target))
   const fragment=id?'#'+id:''
   if(pages[src]) return pages[src][0]+'.html'+fragment
   if(local.has(src))return path.basename(src)
   if(src.match(/\.(png|svg)$/)){
      const dest='doc-'+path.basename(src)
      fs.copyFileSync(path.join(root,src),path.join(root,'web',dest))
      return dest
   }
   const directory = fs.statSync(path.join(root,src)).isDirectory()
   return repo+(directory?'/tree/main/':'/blob/main/')+src+fragment
 }
 let body=md.render(read(key)).replace(/(href|src)="([^"]+)"/g,(_,a,h)=>a+'="'+url(h)+'"')
 if(body.includes('katex-error'))throw Error('Invalid math '+key)
 const toc=Array.from(body.matchAll(/<h2[^>]*id="([^"]+)"[^>]*>(.*?)<\/h2>/g),m=>
      '<a href="#'+m[1]+'">'+m[2]+'</a>').join('')
 const links = Object.values(pages).map(([id,title])=>'<a '+(file===id?'aria-current="page" ':'')+'href="'+id+'.html">'+title+'</a>').join('')
 write(file+'.html','<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'+
 '<title>kinetic · '+name+'</title><link rel="icon" href="kinetic.png"><link rel="stylesheet" href="guide.css">'+
 '<header><a href="/" class="brand"><img src="kinetic.png" alt="">kinetic</a><nav>'+links+'</nav><a class="studio" href="/">Open studio ↗</a></header>'+
 '<main><aside><div class="rail"><div class="cap">On this page</div>'+toc+
 '<div class="cap">Resources</div><a href="results.html">Clip explorer</a><a href="openapi.json">OpenAPI schema</a><a href="'+hub+'">Hugging Face ↗</a><a href="'+repo+'">GitHub ↗</a></div></aside>'+
 '<article>'+body+'</article></main><script src="guide.js"></script></html>\n')
}
