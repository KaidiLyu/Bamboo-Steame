// Visualize results of run_video_experiment.py. The renderer never computes predictions.
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto')
const {spawnSync,spawn}=require('node:child_process'),{once}=require('node:events')
const {createCanvas,ImageData,GlobalFonts}=require('@napi-rs/canvas')
const [source,run,output,mode]=process.argv.slice(2)
if(!output)throw Error('node scripts/render_video_demo.cjs input.mp4 RUN_DIR OUTPUT_DIR [preview]')
const ff=process.env.FFMPEG||'ffmpeg', read=f=>fs.readFileSync(path.join(run,f))
const D=JSON.parse(read('run.json')),N=D.frames.length, n=D.variants.length, L=D.side
if(crypto.createHash('sha256').update(fs.readFileSync(source)).digest('hex')!==D.input_sha256)throw Error('Different video')
if(!D.variants.includes('GradientSHAP_scaled_raw')|| !D.variants.includes('KernelSHAP_scaled_raw')||D.groups.length!==6)throw Error('This demo needs all five explainers.')
if(N>1200)throw Error('For this optional short demo use --limit 1200 or less')
const masks=read('masks.bin')
if(masks.length!==N*n*L*L/8)throw Error('mask length mismatch')
const out=f=>path.join(output,f);fs.mkdirSync(output,{recursive:true})
const parseRate=s=>s.split('/').reduce((a,b)=>Number(a)/Number(b)),fps=Number(parseRate(D.fps)),speed=Math.min(10,fps)
function decode(more,form,limit){
 const proc=spawnSync(ff,['-nostdin','-v','error','-i',source,'-an','-vf','fps='+D.fps+',scale=640:360:force_original_aspect_ratio=decrease:flags=bilinear,setsar=1',...more,...form,'pipe:1'],{maxBuffer:limit})
 if(proc.status)throw Error('Decode failed '+proc.stderr)
 return proc.stdout
}
const ppm=decode(['-frames:v','1'],['-c:v','ppm','-f','image2pipe'],2000000)
const [width,height]=ppm.subarray(0,65).toString('ascii').split('\n')[1].split(' ').map(Number)
const count=width*height, video=decode(['-frames:v',String(N)],['-f','rawvideo','-pix_fmt','rgb24'],3*count*N+65536)
if(video.length!==3*count*N)throw Error('Video and mask counts differ')
const W=1600,H=1080,cv=createCanvas(W,H),c=cv.getContext('2d')
const bank=createCanvas(width,height),view=bank.getContext('2d'),pix=new ImageData(width,height)
const bg=D.mean.map(x=>Math.round(255*x)),mapping=new Int32Array(count)
for(let p=0;p<count;p++)mapping[p]=Math.floor((Math.floor(p/width)+.5)*L/height)*L+Math.floor((p%width+.5)*L/width)
const ink='#F4F6F7', muted='#AFBCC8', light='#D1D9E1', accent='#68E1C2',gold='#FFCB7D',bad='#FF948E',dark='#0D161F',rule='#334453'
const fonts=GlobalFonts.families.map(x=>x.family)
const cn=['Hiragino Sans GB','PingFang SC','Microsoft YaHei','Noto Sans CJK SC','WenQuanYi Zen Hei'].find(v=>fonts.includes(v))||'sans-serif'
const en=['Helvetica Neue','Arial','DejaVu Sans'].find(v=>fonts.includes(v))||'sans-serif'
function t(s,x,y,size,color=ink,bold=false,align='left',limit=2000){
 c.font=(bold?'bold ':'')+size+'px "'+(/[^\u0000-\u00ff]/.test(s)?cn:en)+'"'
 c.textAlign=align;c.textBaseline='alphabetic';c.fillStyle=color
 if(c.measureText(s).width>limit)throw Error('Label too long '+s+' '+c.measureText(s).width)
 c.fillText(s,x,y)
}
function box(x,y,w,h,col){c.fillStyle=col;c.fillRect(x,y,w,h)}
function point(x,y,r,col){c.beginPath();c.arc(x,y,r,0,Math.PI*2);c.fillStyle=col;c.fill()}
function frame(i,k,x,y,w,h){
 const arr=pix.data,base=i*count*3,mb=(i*n+k)*L*L/8
 for(let p=0;p<count;p++){
  const q=mapping[p],hit=k<0||((masks[mb+(q>>3)]>>(7-(q&7)))&1),s=base+p*3
  arr[4*p]=hit?video[s]:bg[0];arr[4*p+1]=hit?video[s+1]:bg[1];arr[4*p+2]=hit?video[s+2]:bg[2];arr[4*p+3]=255
 }
 view.putImageData(pix,0,0)
 const r=Math.min(w/width,h/height),tw=width*r,th=height*r
 box(x,y,w,h,'#05090D');c.drawImage(bank,x+(w-tw)/2,y+(h-th)/2,tw,th)
}
const pct=x=>(x*100).toFixed(1)+'%', C=['丁鲷','英国史宾格犬','磁带机','链锯','教堂','圆号','垃圾车','加油机','高尔夫球','降落伞']
const key=(name,v)=>D.variants.indexOf(name+'_scaled_'+v)
const names=['FastSHAP','GradientSHAP','KernelSHAP','Saliency','Input×Gradient']
function top(i,no,title,suffix){
 box(0,0,W,H,dark)
 t('0'+no+' / 03',40,56,25,accent,true)
 t(title,167,58,39,ink,true)
 t(suffix,704,54,23,muted)
 t((i/fps).toFixed(2)+' s',1290,54,24,light,false,'right')
 t(String(i+1).padStart(String(N).length,'0')+' / '+N+' 帧',1560,54,24,light,true,'right')
 box(40,79,1520,3,rule);box(40,79,1520*(i+1)/N,3,accent)
}
function predict(i,k,x,y){
 const d=D.frames[i]
 if(k===-1){t('原预测   '+C[d.original],x,y,23,ink,false,'right');return}
 const info=d.variants[k],col=info.match?accent:bad
 t(info.match?'预测一致':'改判为'+C[info.masked],x,y,23,col,true,'right',270)
}
function grid(i,ch){
 const name=ch===1?'GradientSHAP':'KernelSHAP'
 top(i,ch,name,'Scaled Values   /   逐帧对照')
 const labels=['输入视频','逐帧共形','平滑并去碎块','清理后加三帧投票']
 const variants=[-1,...['raw','clean','temporal'].map(v=>key(name,v))]
 for(let j=0;j<4;j++){
  const x=40+(j%2)*772,y=138+(j>>1)*473,k=variants[j]
  t(labels[j],x,y-16,26,ink,true)
  if(j)t('保留 '+pct(D.frames[i].variants[k].area),x+304,y-17,22,light)
  predict(i,k,x+748,y-17)
  frame(i,k,x,y,748,420)
 }
 t('灰色为遮挡区域。预测一致仅表示遮挡前后的首选类别相同。',40,1065,20,muted)
 t('回放速度   '+(speed/fps).toFixed(2)+'×',1560,1065,20,muted,false,'right')
}
function chart(i){
 top(i,3,'五种解释器','Scaled Values   /   清理后加三帧投票')
 for(let j=0;j<6;j++){
  const name=j?names[j-1]:'输入视频',k=j?key(name,'temporal'):-1
  const x=40+(j%3)*514,y=150+Math.floor(j/3)*385
  t(name,x,y-20,28,ink,true)
  if(j)t('保留 '+pct(D.frames[i].variants[k].area),x+492,y-20,22,light,false,'right')
  frame(i,k,x,y,492,277)
  predict(i,k,x+492,y+311)
  if(j)t('连通块  '+D.frames[i].variants[k].components,x,y+312,22,muted)
 }
 box(40,884,1520,1,rule)
 t('保留面积随时间的变化',40,933,24,muted,true)
 t('0% – 100%',40,979,23,muted)
 let colors=['#6DE1C2','#EDBD6A','#A4B4FF','#FE9294','#7FCBFA']
 let left=358,range=1200
 for(let j=0;j<5;j++){
   const k=key(names[j],'temporal'),color=colors[j]
   point(left+238*j,1045,6,color); t(names[j],left+238*j+14,1053,21,light)
   c.strokeStyle=color;c.lineWidth=2.3;c.beginPath()
   for(let g=0;g<N;g++){
    const x=left+range*g/Math.max(N-1,1),y=1012-108*D.frames[g].variants[k].area
    if(g)c.lineTo(x,y);else c.moveTo(x,y)
   }
   c.stroke()
 }
 const x=left+range*i/Math.max(1,N-1);box(x-1,900,2,117,ink)
}
function summary(){
 box(0,0,W,H,dark)
 t('五种解释器的逐帧结果',52,78,43,ink,true)
 t('Scaled Values    /    '+N+' 帧    /    目标 95%',1548,75,26,muted,false,'right')
 t('每列从左到右依次为',52,146,24,muted)
 ;['逐帧共形','平滑并去碎块','再加三帧投票'].forEach((s,j)=>{let x=340+305*j;point(x,136,7,[light,gold,accent][j]);t(s,x+16,146,25,[light,gold,accent][j],true)})
 box(52,184,1496,1,rule)
 let cols=[470,902,1335]
 t('解释器',52,241,25,muted,true)
 ;['预测一致帧数','平均保留面积','运动对齐后相邻帧 IoU'].forEach((s,j)=>t(s,cols[j],241,25,ink,true,'center'))
 names.forEach((name,i)=>{
  const y=318+i*102
  box(52,y-48,1496,1,rule)
  t(name,52,y+13,27,ink,true,'left',260)
  ;['raw','clean','temporal'].forEach((v,j)=>{
    const a=D.summary[key(name,v)],color=[light,gold,accent][j]
    ;[String(a.matched),pct(a.mean_area),a.aligned_iou==null?'–':a.aligned_iou.toFixed(3)].forEach((s,k)=>t(s,cols[k]+(j-1)*(k===0?99:133),y+13,29,color,j===2,'center'))
  })
 })
 box(52,782,1496,1,rule)
 t('面积是保留像素的比例。IoU 越高，运动对齐后相邻两帧的区域重叠越多。',52,844,25,light)
 t('一致帧数比较遮挡前后的预测。原分类器本身也可能判断错误。',52,892,25,light)
 t('使用 '+D.calibration_size+' 张 Imagenette 图片校准。三帧投票是额外的离线实验，视频级覆盖率尚未验证。',52,940,25,light)
 t('ResNet-50    /    FastSHAP 试训版    /    KernelSHAP 每帧采样 25 次',52,1027,22,muted)
}
const screenshot=(f)=>fs.writeFileSync(f,cv.toBuffer('image/png'))
const demo=path.join(run,'previews')
fs.mkdirSync(demo,{recursive:true})
grid(Math.min(16,N-1),1);screenshot(path.join(demo,'comparison.png'))
grid(Math.min(22,N-1),2);screenshot(path.join(demo,'kernel.png'))
chart(Math.min(57,N-1));screenshot(path.join(demo,'overview.png'))
summary();screenshot(out('VideoResults.png'))
if(mode==='preview')process.exit()
async function movie(){
 const enc=spawn(ff,['-y','-nostdin','-v','error','-f','rawvideo','-pix_fmt','rgba','-s',W+'x'+H,'-r',String(speed),'-i','pipe:0','-an','-pix_fmt','yuv420p','-c:v','libx264','-crf','16','-preset','veryfast','-threads','4','-movflags','+faststart',out('ConformalVideo.mp4')],{stdio:['pipe','ignore','inherit']})
 const done=once(enc,'close')
 const send=async()=>{const bytes=Buffer.from(c.getImageData(0,0,W,H).data.buffer);if(!enc.stdin.write(bytes))await once(enc.stdin,'drain')}
 try{
  for(let section=1;section<=3;section++){
   for(let i=0;i<N;i++){if(section<3)grid(i,section);else chart(i);await send()}
   console.log('Rendered',section)
  }
  summary();for(let i=0;i<Math.round(speed*5);i++)await send()
 }finally{enc.stdin.end()}
 if((await done)[0])throw Error('encoder failed')
}
movie().catch(e=>{console.error(e);process.exitCode=1})
