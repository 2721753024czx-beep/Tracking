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
  if (!response.ok) throw Error(result.error)
  return result
}
const status = text => { $('status').textContent = text }
const error = reason => status(reason.message)
let cameras = {}, draft = {}, image = '', job, selected, snapshot
const video = $('video')
const selection = $('selection')
const clock = seconds => {
  const centiseconds = Math.max(0, Math.round(seconds * 100))
  const value = Math.floor(centiseconds / 100)
  const whole = [Math.floor(value / 3600), Math.floor(value / 60) % 60, value % 60]
    .map(part => String(part).padStart(2, '0')).join(':')
  return centiseconds % 100 ? whole + '.' + String(centiseconds % 100).padStart(2, '0') : whole
}
function play(media, at, name, autoplay) {
  $('viewTitle').textContent = '当前查看 · ' + name
  selection.hidden = true
  const url = '/video/' + media
  const seek = () => {
    video.currentTime = at
    if (autoplay) video.play().catch(error)
  }
  if (video.getAttribute('src') === url && video.readyState) seek()
  else {
    video.onloadedmetadata = seek
    video.src = url
  }
}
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
  if (camera?.media) play(camera.media, 0, camera.name, false)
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
  $('topology').textContent = Object.keys(cameras).length + ' 台摄像头 · ' +
    Object.values(cameras).reduce((count, camera) => count + camera.neighbors.length, 0) + ' 条邻接'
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
  for (const [id, camera] of Object.entries(draft)) {
    const row = make('div', null, $('cameras'))
    row.className = 'camera'
    input(row, '摄像头名称 / 位置', camera.name, value => { camera.name = value }).onchange = renderSettings
    input(row, '录像起始偏移（秒）', camera.offset, value => { camera.offset = value }, 'number')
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
    const targets = make('select', null, make('label', '出口相邻摄像头（可多选）', row))
    targets.multiple = true
    for (const [key, target] of Object.entries(draft)) {
      if (key === id) continue
      const option = make('option', target.name || '未命名', targets)
      option.value = key
      option.selected = camera.neighbors.includes(key)
    }
    targets.onchange = () => { camera.neighbors = Array.from(targets.selectedOptions, option => option.value) }
    button('移除机位', row, () => {
      delete draft[id]
      for (const remaining of Object.values(draft)) remaining.neighbors = remaining.neighbors.filter(key => key !== id)
      renderSettings()
    })
  }
}
$('add').onclick = () => {
  draft[crypto.randomUUID()] = {name: '', offset: 0, duration: 20, neighbors: []}
  renderSettings()
}
$('save').onclick = async () => {
  try {
    cameras = await api('/api/cameras', draft)
    refresh()
    status('摄像头与邻接已保存')
  } catch (reason) { error(reason) }
}
function openClip(clip) {
  selected = clip.id
  play(clip.media, clip.seek, clip.name, true)
  render(snapshot)
}
function clipButton(clip, parent) {
  const item = button(clock(clip.start) + ' · ' + clip.name, parent, () => openClip(clip))
  item.classList.toggle('selected', clip.id === selected)
  return item
}
function render(result) {
  snapshot = result
  for (const id of ['timeline','features','detail','queue','clips','logs']) $(id).replaceChildren()
  $('last').textContent = result.last ? '最后出现：' + result.last.name + ' · ' + clock(result.last.end)
    : result.status === 'running' ? '正在查找' : '暂无匹配'
  const edge = result.logs.filter(entry => entry.text.startsWith('由 ')).at(-1)
  $('alert').textContent = edge ? clock(edge.time) + ' · ' + edge.text : ''
  for (const entry of [...result.logs].sort((a,b) => a.time - b.time)) make('li', clock(entry.time) + ' · ' + entry.text, $('logs'))
  for (const node of result.nodes) {
    const card = make('article', null, $('timeline'))
    card.className = 'node'
    const count = new Set(node.clips.map(clip => clip.camera)).size
    make('strong', count > 1 ? count + ' 路分支' : clock(node.start), card)
    for (const clip of node.clips) {
      const item = clipButton(clip, card)
      if (clip.id === result.last?.id) item.append(make('small', ' · 最后出现'))
    }
  }
  const clip = result.clips.find(item => item.id === selected)
  if (clip) {
    make('p', clip.name + ' · ' + clock(clip.start) + ' 至 ' + clock(clip.end), $('detail'))
    make('p', '起始 ReID 相似度 ' + clip.score.toFixed(2), $('detail'))
    for (const sample of clip.samples) {
      const figure = make('figure', null, $('features'))
      const preview = make('img', null, figure)
      preview.src = sample.image
      preview.alt = '目标跟踪采样'
      make('figcaption', clock(clip.start + sample.time - clip.seek), figure)
    }
  } else make('p', '选择时间线上的录像节点', $('detail'))
  for (const item of [...result.clips].sort((a,b) => a.start - b.start)) {
    const row = make('div', null, $('clips'))
    row.className = 'row ' + (result.reviews[item.id] || '')
    clipButton(item, row)
    make('span', '至 ' + clock(item.end), row)
    const review = make('div', null, $('queue'))
    review.className = row.className
    clipButton(item, review)
    const state = result.reviews[item.id] || 'pending'
    make('span', {pending:'待确认', confirmed:'已确认', excluded:'已排除'}[state], review)
    for (const [decision, label] of Object.entries({confirmed:'确认', excluded:'排除', pending:'撤回'})) {
      if (decision === state) continue
      button(label, review, async () => {
        try {
          await api('/api/review', {job, clip:item.id, decision})
          render(await api('/api/job/' + job))
        } catch (reason) { error(reason) }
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
    job = (await api('/api/search', {image, camera:$('seed').value, start:$('start').value,
      end:$('end').value, threshold:$('threshold').value})).id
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
    if (result.status === 'error') throw Error(result.error)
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
