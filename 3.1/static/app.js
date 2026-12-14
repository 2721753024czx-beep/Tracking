const $ = id => document.getElementById(id)
const make = (tag, text, parent) => {
  const item = document.createElement(tag)
  if (text != null) item.textContent = text
  if (parent) parent.append(item)
  return item
}
const button = (text, parent, action) => {
  const item = make('button', text, parent)
  item.onclick = action
  return item
}
const api = async (path, payload) => {
  const response = await fetch(path, payload === undefined ? {} : {
    method: 'POST', body: payload instanceof File ? payload : JSON.stringify(payload),
    headers: {'Content-Type': payload instanceof File ? 'application/octet-stream' : 'application/json'}
  })
  const result = await response.json()
  if (!response.ok) throw Error('操作未完成')
  return result
}
const status = text => { $('status').textContent = text }
const error = () => status('操作未完成，请检查录像与配置后重试')
let cameras = {}, draft = {}, image = '', job, selected, snapshot, playing, playbackBase
const video = $('video'), selection = $('selection')
const midnight = new Date().setHours(0,0,0,0)/1000
const absolute = time => time < 86400 ? midnight+time : time
const clock = time => new Date(absolute(time)*1000).toLocaleTimeString('zh-CN',{hour12:false})
function localInput(time) {
  const date = new Date(absolute(time)*1000)
  return new Date(date.getTime()-date.getTimezoneOffset()*60000).toISOString().slice(0,19)
}
function play(media, at, name, autoplay, clip, origin) {
  playing=clip
  playbackBase=origin
  $('viewTitle').textContent='当前查看 · '+name
  selection.hidden=true
  const url='/video/'+media
  const seek=()=>{
    video.currentTime=at
    paintPlayback()
    if(autoplay) video.play().catch(()=>{$('toggle').textContent='播放录像'})
  }
  if(video.getAttribute('src')===url && video.readyState) seek()
  else { video.onloadedmetadata=seek; video.src=url }
}
function paintPlayback() {
  const time=video.currentTime
  const frame=playing?.boxes?.findLast(box=>box[0]<=time+.015)
  const box=$('trackBox')
  box.hidden=!selection.hidden || !frame || time-frame[0]>.34 || !video.videoWidth
  if(!box.hidden) {
    const ratio=Math.min(video.clientWidth/video.videoWidth,video.clientHeight/video.videoHeight)
    const w=ratio*video.videoWidth,h=ratio*video.videoHeight
    box.style.left=((video.clientWidth-w)/2+frame[1]*w)+'px'
    box.style.top=((video.clientHeight-h)/2+frame[2]*h)+'px'
    box.style.width=((frame[3]-frame[1])*w)+'px'
    box.style.height=((frame[4]-frame[2])*h)+'px'
    box.classList.toggle('edge-right',frame[3]>.76)
    box.firstElementChild.textContent='跟踪中 · 目标 '+(frame[5]??'待核对')
  }
  const now=playbackBase+time
  const trigger=playing?.alerts?.findLast(item=>item.time<=now+.02 && now-item.time<=2.5)
  $('edgeNotice').hidden=!trigger
  if(trigger) $('edgeNotice').textContent=trigger.targets.length
    ?'已触发相邻摄像头 '+trigger.targets.join('、'):'最后出现：'+playing.name
  $('playerClock').textContent=Number.isFinite(now)?clock(now):''
  if(video.duration>0) $('scrub').value=1000*time/video.duration
  $('toggle').textContent=video.paused?'播放录像':'暂停录像'
}
for(const event of ['timeupdate','seeked','loadeddata','pause','play','emptied']) video.addEventListener(event,paintPlayback)
new ResizeObserver(paintPlayback).observe(video)
video.addEventListener('error',()=>status('无法播放此录像，请检查录像格式'))
$('toggle').onclick=()=>{
  if(!video.getAttribute('src')) return status('请先选择一段录像')
  if(video.paused) video.play().catch(()=>status('暂时无法播放，请重新选择录像'))
  else video.pause()
}
$('scrub').oninput=()=>{if(video.duration>0) video.currentTime=video.duration*$('scrub').value/1000}
function setReference(source) {
  image = source
  $('reference').src = source
  $('reference').hidden = false
}
$('photo').onchange = () => {
  const file = $('photo').files[0]
  if (!file) return
  const reader = new FileReader()
  reader.onload = () => setReference(reader.result)
  reader.readAsDataURL(file)
}
$('box').onclick = () => {
  if (!video.videoWidth) return status('请先打开一段录像')
  video.pause()
  const scale = Math.min(video.clientWidth / video.videoWidth, video.clientHeight / video.videoHeight)
  selection.width = Math.round(video.videoWidth * scale)
  selection.height = Math.round(video.videoHeight * scale)
  selection.style.left = (video.clientWidth - selection.width) / 2 + 'px'
  selection.style.top = (video.clientHeight - selection.height) / 2 + 'px'
  selection.hidden = false
  paintPlayback()
  status('拖动鼠标框住目标')
}
let corner
selection.onpointerdown = event => {
  corner = [event.offsetX, event.offsetY]
  selection.setPointerCapture(event.pointerId)
}
function rectangle(event) {
  const x = Math.max(0, Math.min(selection.width, event.offsetX))
  const y = Math.max(0, Math.min(selection.height, event.offsetY))
  return [Math.min(x, corner[0]), Math.min(y, corner[1]), Math.abs(x - corner[0]), Math.abs(y - corner[1])]
}
selection.onpointermove = event => {
  if (!corner) return
  const context = selection.getContext('2d')
  context.clearRect(0, 0, selection.width, selection.height)
  context.strokeStyle = '#976dff'
  context.lineWidth = 3
  context.strokeRect(...rectangle(event))
}
selection.onpointerup = event => {
  if (!corner) return
  const [x,y,w,h] = rectangle(event)
  corner = null
  selection.getContext('2d').clearRect(0, 0, selection.width, selection.height)
  if (w < 5 || h < 5) return
  const crop = document.createElement('canvas')
  crop.width = w
  crop.height = h
  const sx = video.videoWidth / selection.width
  const sy = video.videoHeight / selection.height
  crop.getContext('2d').drawImage(video, x*sx, y*sy, w*sx, h*sy, 0, 0, w, h)
  setReference(crop.toDataURL('image/jpeg'))
  selection.hidden = true
  status('已框选目标')
}
function seedPreview() {
  const camera = cameras[$('seed').value]
  const start = camera?.recorded_at ?? absolute(camera?.offset ?? 0)
  $('start').value = localInput(start)
  $('end').value = localInput(start + 60)
  if (camera?.media) play(camera.media, 0, camera.name, false, null, start)
  else {
    video.removeAttribute('src')
    video.load()
    $('viewTitle').textContent = '当前查看录像'
  }
}
$('seed').onchange = seedPreview
function refresh() {
  const current = $('seed').value
  $('seed').replaceChildren()
  for (const [id, camera] of Object.entries(cameras)) make('option', camera.name, $('seed')).value = id
  if (cameras[current]) $('seed').value = current
  $('topology').textContent = Object.values(cameras).some(camera => camera.neighbors.length)
    ? '邻接联动：已启用' : '邻接联动：未配置'
  seedPreview()
}
function page(setting) {
  $('work').hidden = setting
  $('manage').hidden = !setting
  $('home').toggleAttribute('aria-current', !setting)
  $('settings').toggleAttribute('aria-current', setting)
}
$('home').onclick = () => page(false)
$('settings').onclick = () => {
  draft = structuredClone(cameras)
  renderSettings()
  page(true)
}
function input(parent, label, value, update, type = 'text') {
  const field = make('input', null, make('label', label, parent))
  field.type = type
  field.value = value
  field.oninput = () => update(type === 'number' ? field.valueAsNumber : field.value)
  return field
}
function renderSettings() {
  $('cameras').replaceChildren()
  renderTopology()
  for (const [id, camera] of Object.entries(draft)) {
    const row = make('div', null, $('cameras'))
    row.className = 'camera'
    input(row, '摄像头名称 / 位置', camera.name, value => { camera.name = value }).onchange = renderSettings
    input(row, '录像起始时间', localInput(camera.recorded_at ?? camera.offset ?? 0),
      value => { camera.recorded_at = Date.parse(value) / 1000 }, 'datetime-local').step = '1'
    const file = input(row, camera.media ? '更换录像（已导入）' : '导入 MP4 录像', '', () => {}, 'file')
    file.accept = 'video/mp4'
    file.onchange = async () => {
      if (!file.files[0]) return
      $('save').disabled = true
      try {
        camera.media = (await api('/api/upload', file.files[0])).media
        status('录像已上传，保存后生效')
        renderSettings()
      } catch (reason) { error(reason) }
      finally { $('save').disabled = false }
    }
    input(row, 'RTSP 地址（可选）', camera.stream ?? '', value => { camera.stream = value })
    input(row, 'RTSP 采集秒数', camera.duration, value => { camera.duration = value }, 'number')
    const targets = make('fieldset', null, row)
    make('legend', '出口相邻摄像头', targets)
    for (const [key, target] of Object.entries(draft)) {
      if (key === id) continue
      const label = make('label', null, targets)
      const check = make('input', null, label)
      check.type = 'checkbox'
      check.checked = camera.neighbors.includes(key)
      make('span', target.name || '未命名', label)
      check.onchange = () => {
        camera.neighbors = check.checked ? [...camera.neighbors, key] : camera.neighbors.filter(item => item !== key)
        renderTopology()
      }
    }
    button('移除机位', row, () => {
      delete draft[id]
      for (const remaining of Object.values(draft)) remaining.neighbors = remaining.neighbors.filter(key => key !== id)
      renderSettings()
    })
  }
}
$('add').onclick = () => {
  draft[crypto.randomUUID()] = {name: '', recorded_at: midnight, duration: 20, neighbors: []}
  renderSettings()
}
$('save').onclick = async () => {
  try {
    for (const camera of Object.values(draft)) camera.recorded_at ??= absolute(camera.offset ?? 0)
    cameras = await api('/api/cameras', draft)
    renderTopology()
    refresh()
    status('摄像头与邻接已保存')
  } catch (reason) { error(reason) }
}
function svg(tag, attrs, parent) {
  const item = document.createElementNS('http://www.w3.org/2000/svg', tag)
  for (const [key, value] of Object.entries(attrs)) item.setAttribute(key, value)
  parent.append(item)
  return item
}
function renderTopology() {
  const target = $('topologyMap')
  target.replaceChildren()
  const entries = Object.entries(draft)
  if (!entries.length) return
  const headings = make('div', null, target)
  headings.className = 'topology-band topology-head'
  make('strong', '起点摄像头', headings)
  make('strong', '出向邻接', headings)
  const diagram = make('div', null, target)
  diagram.className = 'topology-bands'
  diagram.setAttribute('role', 'group')
  diagram.setAttribute('aria-label', '摄像头有向邻接图')
  for (const [index, [id, camera]] of entries.entries()) {
    const neighbors = [...new Set(camera.neighbors)].filter(key => key !== id && draft[key])
    const band = make('div', null, diagram)
    band.className = 'topology-band'
    const source = make('strong', camera.name || '未命名摄像头', band)
    source.className = 'topology-node topology-source'
    if (!neighbors.length) {
      make('span', '无出向邻接', band).className = 'topology-empty'
      continue
    }
    const height = neighbors.length * 40
    const connector = svg('svg', {viewBox: `0 0 100 ${height}`, height, preserveAspectRatio: 'none', 'aria-hidden': 'true'}, band)
    const arrow = 'neighbor-arrow-' + index
    const marker = svg('marker', {id: arrow, markerWidth: 7, markerHeight: 7, refX: 7, refY: 3.5,
      orient: 'auto'}, svg('defs', {}, connector))
    svg('path', {d: 'M0 0 L7 3.5 L0 7 Z', fill: '#6745d4'}, marker)
    const targets = make('ul', null, band)
    targets.className = 'topology-targets'
    for (const [slot, key] of neighbors.entries()) {
      const y = slot * 40 + 20
      svg('path', {d: `M 0 ${height / 2} C 34 ${height / 2} 66 ${y} 97 ${y}`,
        fill: 'none', stroke: '#6745d4', 'stroke-width': 2, 'marker-end': `url(#${arrow})`}, connector)
      make('li', draft[key].name || '未命名摄像头', targets).className = 'topology-node'
    }
  }
}

function openClip(clip, at = clip.start) {
  selected = clip.id
  const base = clip.start - clip.seek
  play(clip.media, at - base, clip.name, true, clip, base)
  render(snapshot)
}
function thumb(clip, parent) {
  const sample = clip.samples[0]
  if (!sample) return
  const img = make('img', null, parent)
  img.src = sample.image
  img.alt = '目标缩略图'
  return img
}
const interval = clip => clock(clip.start) + ' – ' + clock(clip.end)
const duration = clip => {
  const length = Math.max(0, Math.round(clip.end - clip.start))
  return `${Math.floor(length/60)}:${String(length%60).padStart(2,'0')}`
}
function drawAxis(result) {
  const clips = result.clips
  if (!clips.length) return
  const min = Math.floor(Math.min(...clips.map(clip => clip.start)))
  const max = Math.max(min+1, Math.ceil(Math.max(...clips.map(clip => clip.end))))
  const width = Math.max(750, $('timeline').clientWidth - 6)
  const x = time => 22 + (time-min)/(max-min)*(width-180)
  const plot = make('div', null, $('timeline'))
  plot.className = 'plot'
  plot.style.width = width + 'px'
  const art = svg('svg',{width,height:500,'aria-hidden':'true'},plot)
  svg('line',{x1:17,y1:32,x2:width-145,y2:32,stroke:'#7852e4','stroke-width':3},art)
  const step = Math.max(1,Math.ceil((max-min)/6))
  for(let time=min;time<=max;time+=step) {
    svg('line',{x1:x(time),x2:x(time),y1:25,y2:37,stroke:'#7852e4'},art)
    svg('text',{x:x(time),y:18,'text-anchor':'middle'},art).textContent=clock(time)
  }
  const lanes = []
  for(const clip of clips) {
    const related = clips.filter(item => item.camera !== clip.camera && item.start < clip.end && item.end > clip.start)
    const branch = related.length > 0
    const anchor = branch ? Math.min(clip.start,...related.map(item=>item.start)) : clip.start
    const anchorX = x(anchor)
    const left = x(clip.start)
    let lane = lanes.findIndex(right => right+10 < left)
    if(lane<0) lane=lanes.length
    lanes[lane]=left+144
    const top=58+lane*112
    const excluded=result.reviews[clip.id]==='excluded'
    svg('path',{d:`M ${anchorX} 32 V ${top-12} H ${left+14} V ${top}`,
      fill:'none',stroke:excluded?'#aaa3b7':'#9579eb','stroke-width':2,
      'stroke-dasharray':excluded?'5 4':'none'},art)
    svg('circle',{cx:anchorX,cy:32,r:4,fill:'#fff',stroke:'#7852e4','stroke-width':2},art)
    const card = button('',plot,()=>openClip(clip))
    card.className = 'axis-card' + (excluded?' excluded':'') + (clip.id===selected?' selected':'') +
      (clip.id===result.last?.id?' final':'')
    card.style.left=left+'px'
    card.style.top=top+'px'
    thumb(clip,card)
    const text=make('span',null,card)
    make('strong',clip.name,text)
    make('small',clock(clip.start)+' · '+duration(clip),text)
    if(excluded) make('small','已排除',text)
    else if(clip.id===result.last?.id || clip.alerts?.some(item=>!item.targets.length)) {
      make('small','最后出现：'+clip.name,text)
      svg('circle',{cx:x(clip.end),cy:32,r:6,fill:'#a13377',stroke:'#fff','stroke-width':2},art)
      if(clip.id===result.last?.id) {
        const final = button('最后出现',plot,()=>openClip(clip,clip.end))
        final.className='last-marker'
        final.style.left=x(clip.end)+'px'
      }
    } else if(branch) {
      const count = new Set([clip.camera,...related.map(item=>item.camera)]).size
      make('small',count>1?count+' 路分支':'并行候选',text)
    }
  }
  const height=60+lanes.length*112
  plot.style.height=height+'px'
  art.setAttribute('height',height)
}
function drawClips(result) {
  $('clips').replaceChildren()
  for(const clip of result.clips) {
    if($('clipFilter').value && $('clipFilter').value!==clip.camera) continue
    const item=button('',$('clips'),()=>openClip(clip))
    item.className='clip-tile'+(result.reviews[clip.id]==='excluded'?' excluded':'')
    thumb(clip,item)
    const text=make('span',null,item)
    make('strong',clip.name,text)
    make('small',interval(clip),text)
  }
}
$('clipFilter').onchange=()=>{ if(snapshot)drawClips(snapshot) }
function render(result) {
  snapshot=result
  for(const id of ['timeline','features','detail','queue','logs']) $(id).replaceChildren()
  $('last').textContent=result.last?'最后出现：'+result.last.name+' · '+clock(result.last.end)
    : result.status==='running'?'正在查找':'暂无匹配'
  const filter=$('clipFilter')
  const previous=filter.value
  filter.replaceChildren()
  make('option','全部摄像头',filter).value=''
  for(const [id,name] of new Map(result.clips.map(clip=>[clip.camera,clip.name]))) make('option',name,filter).value=id
  if([...filter.options].some(option=>option.value===previous)) filter.value=previous
  drawAxis(result)
  drawClips(result)
  for(const entry of [...result.logs].sort((a,b)=>a.time-b.time)) make('li',clock(entry.time)+' · '+entry.text,$('logs'))
  const clip=result.clips.find(item=>item.id===selected)
  if(clip) {
    make('strong',clip.name,$('detail'))
    make('p',interval(clip),$('detail'))
    const alert=clip.alerts?.[0]
    if(alert) button(alert.targets.length ? '查看边缘触发' : '最后出现：'+clip.name,$('detail'),()=>openClip(clip,alert.time))
    for(const sample of clip.samples.slice(0,8)) {
      const figure=make('figure',null,$('features'))
      const preview=make('img',null,figure)
      preview.src=sample.image
      preview.alt='目标跟踪采样'
      make('figcaption',clock(clip.start+sample.time-clip.seek),figure)
    }
  } else make('p','选择时间线上的录像节点',$('detail'))
  for(const item of result.clips) {
    const state=result.reviews[item.id]||'pending'
    const row=make('div',null,$('queue'))
    row.className='candidate '+state
    row.dataset.clip=item.id
    thumb(item,row)
    const metadata=make('div',null,row)
    make('strong',item.name,metadata)
    make('small',interval(item),metadata)
    make('small','相似度 '+Math.round(item.score*100)+'%',metadata)
    make('span',{pending:'待确认',confirmed:'已确认',excluded:'已排除'}[state],row).className='tag'
    const actions=make('div',null,row)
    actions.className='candidate-actions'
    button('查看录像',actions,()=>openClip(item))
    for(const [decision,label] of Object.entries(state==='pending'?{confirmed:'确认',excluded:'排除'}:{pending:'撤回'})) {
      button(label,actions,async()=>{
        try {
          await api('/api/review',{job,clip:item.id,decision})
          render(await api('/api/job/'+job))
        } catch(reason){ error(reason) }
      })
    }
  }
}
$('search').onsubmit = async event => {
  event.preventDefault()
  if (!image) return status('请上传目标照片或在录像上框选')
  const submit = event.currentTarget.querySelector('[type=submit]')
  submit.disabled = true
  try {
    selected = undefined
    job = (await api('/api/search', {image, camera:$('seed').value, start:Date.parse($('start').value)/1000,
      end:Date.parse($('end').value)/1000, threshold:$('threshold').value})).id
    status('正在查找目标')
    history.replaceState(null, '', '#' + job)
    await loadJob()
  } catch (reason) { error(reason) }
  finally { submit.disabled = false }
}
async function loadJob() {
  while (true) {
    const result = await api('/api/job/' + job)
    render(result)
    if (result.status === 'error') throw Error('操作未完成')
    if (result.status === 'done') {
      status('查找完成 · ' + result.clips.length + ' 个待核对片段')
      break
    }
    await new Promise(resolve => setTimeout(resolve, 700))
  }
}
api('/api/cameras').then(async result => {
  cameras = result
  refresh()
  const key = location.hash.slice(1)
  if (/^[a-f0-9]{32}$/.test(key)) {
    job = key
    const submit = $('search').querySelector('[type=submit]')
    submit.disabled = true
    try { await loadJob() }
    finally { submit.disabled = false }
  }
}).catch(error)
