import * as THREE from 'three'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js'
import { LESSONS, MODELS, clipName, clipDetails, midiToName, noteToMidi } from './lessons.js'
import audioFiles from './audio-files.json' with { type: 'json' }
import symbols from './symbols.json' with { type: 'json' }

const $ = selector => document.querySelector(selector)
const all = selector => Array.from(document.querySelectorAll(selector))
const icons = {
  play: '<path fill="currentColor" d="M6 4v16l14-8z"/>',
  pause: '<path fill="currentColor" d="M6 4h4v16H6zM14 4h4v16h-4z"/>',
  replay: '<path d="M4 11a8 8 0 1 1 2 7M4 4v7h7"/>',
  menu: '<path d="M3 5h18M3 12h18M3 19h18"/>',
  on: '<path d="M3 9h4l5-5v16l-5-5H3zM16 8q4 4 0 8M19 5q7 7 0 14"/>',
  off: '<path d="M3 9h4l5-5v16l-5-5H3zM16 9l6 6M22 9l-6 6"/>',
  close: '<path d="M5 5l14 14M5 19L19 5"/>',
  right: '<path d="M9 5l7 7-7 7"/>',
  down: '<path d="M6 9l6 6 6-6"/>',
  target: '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
  camera: '<path d="M3 7h4l2-3h6l2 3h4a1 1 0 0 1 1 1v11H2V8z"/><circle cx="12" cy="12.5" r="3.6"/>',
  expand: '<path d="M3 10V3h7M14 3h7v7M21 14v7h-7M10 21H3v-7"/>',
  keyboard: '<rect x="1" y="5" width="22" height="14" rx="3"/><path d="M5 9h.1M9 9h.1M13 9h.1M17 9h.1M5 12h.1M9 12h.1M13 12h.1M17 12h.1M8 15h8"/>'
}

const icon = name => '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="2" aria-hidden="true">' + icons[name] + '</svg>'
all('[data-ic]').forEach(element => { element.innerHTML = icon(element.dataset.ic) })

const groups = [[60, 62, 64, 65, 67, 69, 71, 72], [72, 74, 76, 77, 79, 81, 83, 84], [61, 63, 66, 68, 70, 73, 75, 78, 80, 82]]
const prefixes = ['Ctrl', 'Shift', 'Alt']
const koreanNotes = ['도', '도♯', '레', '레♯', '미', '파', '파♯', '솔', '솔♯', '라', '라♯', '시']
const flatNames = ['레♭', '미♭', '솔♭', '라♭', '시♭']
const views = ['연주자 시점', '위에서 보기', '옆에서 보기', '오른손 확대', '왼손 확대']
const nameFor = midi => midiToName(midi).replace('#', '♯')
const sol = midi => koreanNotes[midi % 12]
const isSharp = midi => midiToName(midi).includes('#')
const handName = hand => hand === 'L' ? '왼손' : '오른손'
const findLesson = id => LESSONS.find(lesson => lesson.id === id)

const state = {
  lesson: findLesson('note'), note: 60, group: 0, hand: 'R', speed: 1,
  view: 0, variant: null, muted: false, time: 0, duration: 0, playing: false,
  played: false, ready: false, clip: null, steps: []
}
let renderer, scene, camera, model, mixer, action, bars = {}, rings = [], activeHighlights = ''
let raf = 0, activation = 0, playGeneration = 0
const modelCache = new Map()
let audioContext
const samples = new Map()
let voices = new Set()
const canvas = $('#canvas')
const dialog = $('dialog')

function staff(midi) {
  const index = [0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6][midi % 12] + 7 * (Math.floor(midi / 12) - 6)
  const y = 55 - 3.75 * (index + 5)
  const down = index >= -1
  let svg = '<g stroke="#566784" stroke-width="1.15">'
  for (let i = 0; i < 5; i++) svg += '<path d="M2 ' + (55 - 7.5 * i) + 'h101"/>'
  for (let pos = 62.5; pos <= y; pos += 7.5) svg += '<path d="M64 ' + pos + 'h21"/>'
  for (let pos = 17.5; pos >= y; pos -= 7.5) svg += '<path d="M64 ' + pos + 'h21"/>'
  svg += '</g><path transform="translate(10,47.5)" fill="#142440" d="' + symbols[0] + '"/>'
  if (isSharp(midi)) svg += '<path transform="translate(53,' + y + ')" fill="#2858c7" d="' + symbols[1] + '"/>'
  svg += '<g fill="#2858c7"><ellipse cx="74" cy="' + y + '" rx="5.4" ry="3.85" transform="rotate(-20 74 ' + y + ')"/><path d="M' + (down ? 69.6 : 78.4) + ' ' + y + 'v' + (down ? 25 : -25) + '" stroke="#2858c7" stroke-width="1.7"/></g>'
  $('#staff').innerHTML = svg
  $('#staff').setAttribute('aria-label', '높은음자리표 ' + nameFor(midi))
}

function diagram() {
  let svg = '<svg aria-hidden="true" viewBox="0 0 318 76">'
  const naturals = [...groups[0], ...groups[1].slice(1)]
  function bar(midi, x, y, height) {
    const color = midi === state.note ? '#ffdb56' : isSharp(midi) ? '#a6bdd8' : '#edf4ff'
    return '<rect x="' + x + '" y="' + y + '" width="17" height="' + height + '" rx="3" fill="' + color + '"/>'
  }
  naturals.forEach((midi, i) => {
    const x = 4 + i * 21
    svg += bar(midi, x, 35, 39 - .65 * i)
    if (i < 14 && isSharp(midi + 1)) svg += bar(midi + 1, x + 10.5, 2 + .5 * i, 29 - .5 * i)
  })
  return svg + '</svg>'
}

function noteTip() {
  const midi = state.note
  return isSharp(midi)
    ? sol(midi) + '과 ' + flatNames[groups[2].indexOf(midi) % 5] + '은 같은 음이에요. 윗줄 가운데를 쳐요.'
    : '아랫줄 ' + sol(midi) + ' 음판의 가운데를 가볍게 쳐요.'
}

function renderLessons() {
  const host = $('#lessons')
  host.replaceChildren()
  for (const section of [...new Set(LESSONS.map(item => item.section))]) {
    const title = document.createElement('h4')
    title.textContent = section
    const list = document.createElement('div')
    list.className = 'lesson-list'
    LESSONS.filter(item => item.section === section).forEach(item => {
      const button = document.createElement('button')
      button.dataset.lesson = item.id
      button.textContent = item.title
      button.setAttribute('aria-pressed', String(item.id === state.lesson.id))
      list.append(button)
    })
    host.append(title, list)
  }
}

function buildSteps() {
  if (state.lesson.still) return []
  if (state.lesson.id === 'note') return [
    { name: '준비', time: .3 },
    { name: '닿는 순간', time: .8035 },
    { name: '돌아오기', time: .95 }
  ]
  if (state.lesson.id === 'step') return [
    { name: '준비', time: .1 },
    { name: '이동', time: 2.5 },
    { name: '돌아오기', time: 6.5 }
  ]
  if (state.lesson.id === 'fourDouble') return [
    { name: '3도', time: .5035 },
    { name: '4도', time: 1.5035 },
    { name: '5도', time: 2.5035 },
    { name: '6도', time: 3.5035 }
  ]
  return (state.clip.steps || []).map((step, i) => ({
    name: ({ scale: ['올라가기', '내려오기'], leap: ['도', '솔'], cross: ['교차 준비', '교차 타격'], double: ['준비', '함께 타격', '돌아오기'], roll: ['교대', '끝맺기'], alternate: ['첫 번째 손', '두 번째 손'], fourSingle: ['준비', '바깥 말렛', '안쪽 말렛'], fourAlternate: ['준비', '안쪽 말렛', '바깥 말렛'], fourLateral: ['준비', '첫 번째 음', '두 번째 음'] }[state.lesson.id] || [])[i] || step.name,
    time: step.time,
    detail: step.name
  }))
}

function renderSteps() {
  const steps = $('#steps')
  steps.replaceChildren()
  steps.hidden = state.steps.length === 0
  state.steps.forEach((step, i) => {
    const button = document.createElement('button')
    button.dataset.step = String(i)
    button.textContent = step.name
    button.disabled = !state.ready
    button.setAttribute('aria-label', (i + 1) + '단계 ' + (step.detail || step.name))
    button.setAttribute('aria-pressed', 'false')
    steps.append(button)
  })
}

function renderVariants() {
  const variants = state.lesson.variants || []
  const host = $('#variants')
  host.replaceChildren()
  host.hidden = variants.length === 0
  variants.forEach(([value, label]) => {
    const button = document.createElement('button')
    button.dataset.variant = value
    button.textContent = label
    button.setAttribute('aria-pressed', String(value === state.variant))
    host.append(button)
  })
}

function sync() {
  const isNote = state.lesson.id === 'note'
  $('#mode span').textContent = state.lesson.title
  $('#name').textContent = isNote ? (state.note === 60 ? '가온 ' : state.note === 84 ? '두 옥타브 위 ' : state.note >= 72 ? '높은 ' : '') + sol(state.note) : state.lesson.title
  $('#pitch').textContent = isNote ? nameFor(state.note) : ''
  $('#staff').toggleAttribute('hidden', !isNote)
  $('#overview').hidden = !isNote
  if (isNote) {
    staff(state.note)
    $('#overview').innerHTML = diagram()
  }
  $('#stage-tip').textContent = state.lesson.description
  $('#tip').textContent = noteTip()
  $('#view span').textContent = views[state.view]
  $('.hands').hidden = !state.lesson.handed
  for (const hand of ['L', 'R']) {
    $('#' + hand).setAttribute('aria-pressed', String(hand === state.hand))
    $('#' + hand).setAttribute('aria-label', handName(hand) + (isNote ? '으로 치기' : ' 먼저'))
  }
  all('.tabs button').forEach((button, index) => button.setAttribute('aria-pressed', String(index === state.group)))
  $('#notes').className = state.group === 2 ? 'sharp' : ''
  $('#notes').innerHTML = groups[state.group].map((midi, index) => '<button aria-pressed="' + (isNote && midi === state.note) + '" data-note="' + midi + '" aria-label="' + sol(midi) + ' ' + nameFor(midi) + ' ' + prefixes[state.group] + '+' + ((index + 1) % 10) + '">' + sol(midi) + '<b>' + nameFor(midi) + '</b><small>' + prefixes[state.group] + '+' + ((index + 1) % 10) + '</small></button>').join('')
  $('#speed').textContent = state.speed + '×'
  $('#speed').setAttribute('aria-label', '보기 속도 ' + state.speed + '배, 속도 바꾸기')
  $('#speed').hidden = !!state.lesson.still
  $('#play').hidden = !!state.lesson.still
  $('#timeline').hidden = !!state.lesson.still
  $('#sound').innerHTML = icon(state.muted ? 'off' : 'on')
  $('#sound').setAttribute('aria-label', state.muted ? '소리 켜기' : '소리 끄기')
  renderVariants()
  renderSteps()
  renderLessons()
  updateControls()
}

function updateControls() {
  $('#play').disabled = !state.ready
  $('#play i').innerHTML = icon(state.playing ? 'pause' : state.played && state.time >= state.duration - .02 ? 'replay' : 'play')
  $('#play span').textContent = state.playing ? '일시정지' : state.played && state.time >= state.duration - .02 ? '다시 보기' : state.played ? '이어 보기' : '시범 보기'
  $('#progress').disabled = !state.ready || !state.duration
  $('#progress').value = state.duration ? String(Math.round(state.time / state.duration * 1000)) : '0'
  const clock = value => Math.floor(value / 60) + ':' + String(Math.floor(value % 60)).padStart(2, '0')
  $('#time').value = clock(state.time) + ' / ' + clock(state.duration)
  const strikes = state.clip?.strikes || []
  const preceding = strikes.filter(event => event.time <= state.time + .005)
  const lastTime = preceding.length ? Math.max(...preceding.map(event => event.time)) : null
  const current = lastTime === null ? [] : strikes.filter(event => Math.abs(event.time - lastTime) < .001)
  const hit = $('#current-hit')
  hit.hidden = state.lesson.id === 'note' || !strikes.length
  if (!hit.hidden) {
    hit.textContent = current.length ? '지금 치는 음  ' + current.map(event => {
      const midi = noteToMidi(event.note)
      return (event.mallet ? event.mallet + '번 ' : handName(event.hand) + ' ') + sol(midi) + (Math.floor(midi / 12) - 1)
    }).join(' · ') : '연주할 음을 여기에서 확인하세요.'
  }
  let selected = -1
  state.steps.forEach((step, i) => { if (state.time + .015 >= step.time) selected = i })
  all('#steps button').forEach((button, index) => button.setAttribute('aria-pressed', String(index === selected)))
}

function setupRenderer() {
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true })
    renderer.setPixelRatio(Math.min(2, devicePixelRatio))
    scene = new THREE.Scene()
    camera = new THREE.PerspectiveCamera(37, 1, .01, 20)
    const light = new THREE.DirectionalLight(0xfff4e9, 2.05)
    light.position.set(-.7, 1.1, .5)
    const fill = new THREE.DirectionalLight(0xfff5ea, .94)
    fill.position.set(.6, .5, -.7)
    scene.add(new THREE.HemisphereLight(0xfff9f4, 0xe5edff, 1.78), light, fill)
    for (let i = 0; i < 4; i++) {
      const ring = new THREE.Group()
      for (const [inner, outer, color] of [[.019, .024, 0xffe653], [.024, .026, 0x633a04], [0, .005, 0xffffff]]) {
        const part = new THREE.Mesh(new THREE.RingGeometry(inner, outer, 32), new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide }))
        part.rotation.x = -Math.PI / 2
        ring.add(part)
      }
      ring.visible = false
      scene.add(ring)
      rings.push(ring)
    }
    new ResizeObserver(resize).observe($('#scene'))
  } catch (error) {
    console.error('WebGL unavailable', error)
    renderer = null
    canvas.hidden = true
    $('#view').hidden = true
    $('#fallback').hidden = false
    $('#fallback').textContent = '이 기기에서는 3D 화면을 열 수 없어요. 다른 브라우저에서 다시 시도해 주세요.'
  }
}

async function getModel(key) {
  if (!modelCache.has(key)) {
    const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder)
    const pending = loader.loadAsync('./' + MODELS[key]).then(gltf => {
      const barGroup = gltf.scene.getObjectByName('bars')
      if (barGroup) {
        for (const bar of barGroup.children) {
          bar.traverse(child => {
            if (child.isMesh && !Array.isArray(child.material)) child.material = child.material.clone()
          })
        }
      }
      return gltf
    }).catch(error => { modelCache.delete(key); throw error })
    modelCache.set(key, pending)
  }
  return modelCache.get(key)
}

function setHighlights(hits) {
  if (!scene || !model) return
  const midis = [...new Set(hits.map(hit => hit.midi))]
  const signature = midis.join(',') + ':' + hits.map(hit => hit.hand || '').join(',')
  if (signature === activeHighlights) return
  activeHighlights = signature
  Object.values(bars).forEach(bar => bar.traverse(object => {
    if (object.isMesh && object.material.emissive) object.material.emissive.setHex(midis.includes(bar.userData.midi) ? 0x945000 : 0)
  }))
  rings.forEach(ring => { ring.visible = false })
  midis.slice(0, rings.length).forEach((midi, index) => {
    const bar = bars[midi]
    if (!bar) return
    const ring = rings[index]
    ring.position.set(bar.position.x, isSharp(midi) ? .027 : .001, bar.position.z)
    ring.visible = true
  })
}

function updateHighlights() {
  if (state.lesson.id === 'note') {
    setHighlights([{ midi: state.note }])
    return
  }
  const hits = (state.clip.strikes || [])
    .filter(event => Math.abs(state.time - event.time) < .09)
    .map(event => ({ ...event, midi: noteToMidi(event.note) }))
  setHighlights(hits)
}

function moveCamera() {
  if (!renderer || !model) return
  if (state.view >= 3) {
    const hand = state.view === 3 ? 'R' : 'L'
    const source = model.getObjectByName('camera_top_' + hand)
    if (source && source.isPerspectiveCamera) {
      model.updateMatrixWorld(true)
      source.getWorldPosition(camera.position)
      source.getWorldQuaternion(camera.quaternion)
      camera.fov = source.fov
      camera.updateProjectionMatrix()
      return
    }
  }
  camera.fov = 37
  const aspect = camera.aspect || 1
  let target
  let distance
  if (state.lesson.camera === 'posture') {
    target = new THREE.Vector3(.08, -.04, .15)
    distance = Math.max(2.8, 2.4 / aspect)
  } else if (state.lesson.camera === 'grip') {
    target = new THREE.Vector3(0, .10, .13)
    distance = Math.max(.9, 1.15 / aspect)
  } else if (state.lesson.model === 'four') {
    target = new THREE.Vector3(.48, .03, .08)
    distance = Math.max(1.55, 1.85 / aspect)
  } else if (state.lesson.model === 'play') {
    target = new THREE.Vector3(.23, .03, .08)
    distance = Math.max(1.25, 1.45 / aspect)
  } else {
    const targetMidi = state.lesson.id === 'note' ? state.note : 60
    const bar = bars[targetMidi]
    const s = state.lesson.id === 'note' ? (state.hand === 'R' ? 1 : -1) : 0
    target = new THREE.Vector3((bar?.position.x || 0) - s * (state.view === 2 ? 0 : .064), .02, (bar?.position.z || 0) + (isSharp(targetMidi) ? .116 : .074))
    distance = Math.max(.92, 1.17 / aspect) * (isSharp(targetMidi) ? 1.03 : 1)
  }
  const dirs = [
    new THREE.Vector3(0, .75, .57),
    new THREE.Vector3(0, 1, .01),
    new THREE.Vector3(state.hand === 'L' ? -1 : 1, .31, .13)
  ]
  if (state.lesson.camera === 'posture' && state.view === 0) dirs[0].set(1, .22, .65)
  camera.position.copy(target).addScaledVector(dirs[state.view].normalize(), distance)
  camera.lookAt(target)
  camera.updateProjectionMatrix()
}

function resize() {
  if (!renderer || !camera) return
  const bounds = $('#scene').getBoundingClientRect()
  if (!bounds.width || !bounds.height) return
  renderer.setSize(bounds.width, bounds.height, false)
  camera.aspect = bounds.width / bounds.height
  moveCamera()
  render()
}

function render() {
  if (renderer && scene && camera) renderer.render(scene, camera)
}

function pose(value) {
  state.time = Math.max(0, Math.min(value, state.duration))
  if (action && mixer) {
    action.time = Math.min(state.time, Math.max(0, action.getClip().duration - .00001))
    mixer.update(0)
    if (state.view >= 3) moveCamera()
    updateHighlights()
    render()
  }
  updateControls()
}

function cancelPlayback() {
  state.playing = false
  playGeneration++
  cancelAnimationFrame(raf)
  updateControls()
}

function silence() {
  for (const source of voices) {
    try { source.stop() } catch {}
  }
  voices = new Set()
}

function wakeAudio() {
  if (state.muted) return
  try {
    audioContext ||= new (window.AudioContext || window.webkitAudioContext)()
    if (audioContext.state === 'suspended') audioContext.resume()
  } catch (error) { console.warn('Audio unavailable', error) }
}

function getSample(midi) {
  if (!audioContext || !audioFiles[midi]) return Promise.resolve(null)
  if (!samples.has(midi)) {
    const pending = fetch('./' + audioFiles[midi])
      .then(response => { if (!response.ok) throw new Error('Audio file unavailable'); return response.arrayBuffer() })
      .then(buffer => audioContext.decodeAudioData(buffer))
      .catch(error => { samples.delete(midi); console.warn('Audio sample unavailable', error); return null })
    samples.set(midi, pending)
  }
  return samples.get(midi)
}

async function prepareSounds(events) {
  const notes = [...new Set(events.map(event => noteToMidi(event.note)))]
  await Promise.all(notes.map(getSample))
}

function playHits(events) {
  if (!audioContext || state.muted || !events.length) return
  const start = audioContext.currentTime + .005
  const gainValue = events.length > 1 ? .38 : state.lesson.id === 'roll' ? .32 : .72
  for (const event of events) {
    const promise = samples.get(noteToMidi(event.note))
    if (!promise) continue
    promise.then(buffer => {
      if (!buffer || state.muted) return
      const source = audioContext.createBufferSource()
      const gain = audioContext.createGain()
      source.buffer = buffer
      gain.gain.value = gainValue
      source.connect(gain).connect(audioContext.destination)
      voices.add(source)
      source.onended = () => voices.delete(source)
      source.start(start)
    })
  }
}

async function play() {
  if (!state.ready || state.lesson.still) return
  if (state.playing) {
    cancelPlayback()
    return
  }
  wakeAudio()
  const token = ++playGeneration
  const events = state.clip.strikes || []
  $('#play').disabled = true
  $('#play span').textContent = '준비 중'
  await prepareSounds(events)
  if (token !== playGeneration || !state.ready) return
  if (state.time >= state.duration - .02) pose(state.lesson.id === 'note' ? .3 : 0)
  state.playing = true
  state.played = true
  updateControls()
  let previous = performance.now()
  function tick(now) {
    if (!state.playing || token !== playGeneration) return
    const elapsed = Math.min((now - previous) / 1000, .12) * state.speed
    previous = now
    const next = Math.min(state.duration, state.time + elapsed)
    const hits = events.filter(event => event.time > state.time && event.time <= next)
    if (hits.length) playHits(hits)
    pose(next)
    if (next >= state.duration) cancelPlayback()
    else raf = requestAnimationFrame(tick)
  }
  raf = requestAnimationFrame(tick)
}

function seek(value, playSound = false) {
  cancelPlayback()
  silence()
  state.played = true
  pose(value)
  if (playSound) {
    const hits = (state.clip.strikes || []).filter(event => Math.abs(event.time - value) < .03)
    if (hits.length) {
      wakeAudio()
      const token = playGeneration
      prepareSounds(hits).then(() => { if (token === playGeneration) playHits(hits) })
    }
  }
}

async function activate(id, options = {}) {
  const lesson = findLesson(id)
  if (!lesson) return
  const request = ++activation
  cancelPlayback()
  silence()
  state.lesson = lesson
  if (state.view >= 3 && !['grip', 'four'].includes(lesson.model)) state.view = 0
  if (options.note !== undefined) state.note = options.note
  if (options.group !== undefined) state.group = options.group
  if (options.hand) state.hand = options.hand
  state.variant = options.variant || lesson.defaultVariant || lesson.variants?.[0]?.[0] || null
  state.ready = false
  state.played = false
  state.time = 0
  const name = clipName(lesson, { midi: state.note, hand: state.hand, variant: state.variant })
  state.clip = clipDetails(lesson, name)
  state.duration = state.clip.seconds || 0
  state.steps = buildSteps()
  sync()
  $('#loading').textContent = '마림바를 준비하고 있어요'
  $('#loading').hidden = false
  try {
    const gltf = await getModel(lesson.model)
    if (request !== activation) return
    const clip = gltf.animations.find(item => item.name === name)
    if (!clip) throw new Error('Animation is missing: ' + name)
    state.duration ||= lesson.still ? 0 : clip.duration
    state.steps = buildSteps()
    if (renderer) {
      if (mixer) mixer.stopAllAction()
      if (model) scene.remove(model)
      model = gltf.scene
      scene.add(model)
      mixer = new THREE.AnimationMixer(model)
      action = mixer.clipAction(clip)
      action.play()
      bars = {}
      const barGroup = model.getObjectByName('bars')
      if (barGroup) for (const bar of barGroup.children) if (bar.userData.midi) bars[bar.userData.midi] = bar
      activeHighlights = ''
      rings.forEach(ring => { ring.visible = false })
      moveCamera()
    }
    state.ready = true
    $('#loading').hidden = true
    sync()
    resize()
    pose(lesson.id === 'note' ? .3 : 0)
    if (options.autoplay) play()
  } catch (error) {
    if (request !== activation) return
    console.error('Could not load lesson', error)
    $('#loading').textContent = '동작을 불러오지 못했어요. 연결 상태를 확인하고 다시 선택해 주세요.'
  }
}



function sheet(title, body) {
  cancelPlayback()
  $('#dialogTitle').textContent = title
  $('#sheet').innerHTML = body
  if (!dialog.open) dialog.showModal()
}

function choices(title, entries, current, callback) {
  sheet(title, '')
  const host = $('#sheet')
  entries.forEach(([label, description], index) => {
    const button = document.createElement('button')
    const text = document.createElement('strong')
    const sub = document.createElement('span')
    text.textContent = label
    sub.textContent = description
    button.append(text, sub)
    button.setAttribute('aria-pressed', String(index === current))
    button.onclick = () => { dialog.close(); callback(index) }
    host.append(button)
  })
}

function help() {
  sheet('연습 안내와 단축키', '<h4>한 음을 익히는 순서</h4><p>음을 고르면 말렛이 음판을 치고 소리가 납니다. 양손을 바꾸거나 ‘닿는 순간’을 눌러 자세를 살펴보세요.</p><h4>연주법 익히기</h4><p>연주법 목록에서 수업을 고르고 재생하세요. 장면 이동 막대와 단계 단추로 원하는 순간을 볼 수 있습니다.</p><h4>키보드로 음 고르기</h4><p>Ctrl + 1~8: 도4부터 도5<br>Shift + 1~8: 도5부터 도6<br>Alt + 1~5: 낮은 반음<br>Alt + 6~9, 0: 높은 반음</p><p>Ctrl + 8과 Shift + 1은 같은 도5입니다. 브라우저가 조합키를 가로채면 음역 탭을 고른 뒤 숫자만 누르세요. 좌우 화살표로 음을 바꾸고 Esc로 열린 창과 확대 화면을 닫을 수 있습니다.</p>')
}

function about() {
  sheet('자료 안내', '<h4>마림바 3D 수업</h4><p>제공된 두 말렛과 스티븐스 네 말렛 3D 자료를 사용합니다. 높은 음 C♯5~C6의 손 동작은 한 옥타브 아래의 동작을 각 음판에 맞춰 옮긴 시안입니다. 자세, 타점, 소리와 동작은 강사 확인 전입니다.</p><p>소리는 제공된 실 말렛 합성음입니다. 3D 화면과 소리의 실제 휴대폰 성능은 기기마다 다를 수 있습니다.</p><p><a href="./licenses/two-mallets.txt" target="_blank" rel="noopener">두 말렛 3D 자료의 라이선스</a><br><a href="./licenses/four-mallets.txt" target="_blank" rel="noopener">네 말렛 3D 자료의 라이선스</a><br><a href="./licenses/audio.txt" target="_blank" rel="noopener">합성음 자료의 라이선스</a><br><a href="./licenses/three.txt" target="_blank" rel="noopener">Three.js 라이선스</a><br><a href="./licenses/meshoptimizer.txt" target="_blank" rel="noopener">meshoptimizer 라이선스</a><br><a href="./licenses/bravura.txt" target="_blank" rel="noopener">악보 기호 라이선스</a></p>')
}

function zoom() {
  const big = document.body.classList.toggle('big')
  $('#zoom').innerHTML = icon(big ? 'close' : 'expand')
  $('#zoom').setAttribute('aria-label', big ? '무대 축소' : '무대 확대')
  for (const element of all('header, aside, footer')) element.inert = big
  resize()
}

function chooseLesson(id) {
  if (!document.body.classList.contains('big')) window.scrollTo({ top: 0, behavior: 'smooth' })
  activate(id)
}

$('#help').onclick = $('#keys').onclick = help
$('#about').onclick = about
$('#close').onclick = () => dialog.close()
dialog.addEventListener('click', event => {
  if (event.target === dialog && event.clientY < dialog.getBoundingClientRect().top) dialog.close()
})
$('#sound').onclick = () => {
  state.muted = !state.muted
  if (state.muted) silence()
  else wakeAudio()
  sync()
}
$('#zoom').onclick = zoom
$('#view').onclick = () => choices('보는 방향', views.slice(0, ['grip', 'four'].includes(state.lesson.model) ? 5 : 3).map((label, index) => [label, ['연주자 쪽에서', '음판과 손의 위치', '높이와 움직임', '오른손 잡는 모습', '왼손 잡는 모습'][index]]), state.view, index => {
  state.view = index
  $('#view span').textContent = views[index]
  moveCamera()
  render()
})
$('#mode').onclick = () => choices('연습 방식', LESSONS.map(item => [item.title, item.section]), LESSONS.indexOf(state.lesson), index => chooseLesson(LESSONS[index].id))
$('#browse-lessons').onclick = () => $('#mode').click()
$('#overview').onclick = () => sheet('음판 위치', '<div class="mapfull">' + diagram() + '</div><p>노란 음판이 지금 고른 ' + nameFor(state.note) + '입니다. 왼쪽 도는 C4, 가운데 도는 C5, 오른쪽 도는 C6입니다.</p>')
$('#lessons').onclick = event => {
  const button = event.target.closest('[data-lesson]')
  if (button) chooseLesson(button.dataset.lesson)
}
$('#play').onclick = play
$('#speed').onclick = () => {
  state.speed = state.speed === 1 ? .5 : state.speed === .5 ? .25 : 1
  $('#speed').textContent = state.speed + '×'
  $('#speed').setAttribute('aria-label', '보기 속도 ' + state.speed + '배, 속도 바꾸기')
}
for (const hand of ['L', 'R']) {
  $('#' + hand).onclick = () => {
    wakeAudio()
    activate(state.lesson.id, { hand, note: state.note, group: state.group, autoplay: state.lesson.id === 'note' })
  }
}
all('.tabs button').forEach((button, index) => {
  button.onclick = () => {
    const note = groups[index].includes(state.note) ? state.note : groups[index][0]
    activate('note', { note, group: index })
  }
})
$('#variants').onclick = event => {
  const button = event.target.closest('[data-variant]')
  if (button) activate(state.lesson.id, { variant: button.dataset.variant })
}
$('#steps').onclick = event => {
  const button = event.target.closest('[data-step]')
  if (button) seek(state.steps[Number(button.dataset.step)].time, true)
}
$('#progress').addEventListener('input', event => seek(Number(event.target.value) / 1000 * state.duration))
$('#notes').onclick = event => {
  const button = event.target.closest('[data-note]')
  if (!button) return
  const note = Number(button.dataset.note)
  wakeAudio()
  activate('note', { note, group: state.group, autoplay: true }).then(() => {
    if (!event.detail) $('#notes [data-note="' + note + '"]')?.focus({ preventScroll: true })
  })
}
canvas.addEventListener('click', event => {
  if (!model || state.lesson.id !== 'note') return
  const bounds = canvas.getBoundingClientRect()
  const raycaster = new THREE.Raycaster()
  raycaster.setFromCamera(new THREE.Vector2(2 * (event.clientX - bounds.left) / bounds.width - 1, 1 - 2 * (event.clientY - bounds.top) / bounds.height), camera)
  const hits = raycaster.intersectObjects(Object.values(bars), true)
  let object = hits[0]?.object
  while (object && !object.userData.midi) object = object.parent
  const note = object?.userData.midi
  if (note >= 60 && note <= 84) {
    wakeAudio()
    activate('note', { note, group: isSharp(note) ? 2 : note === 72 && state.group === 0 ? 0 : note >= 72 ? 1 : 0, autoplay: true })
  }
})
window.addEventListener('keydown', event => {
  if (dialog.open || event.isComposing || event.repeat || event.metaKey || event.getModifierState('AltGraph') || [event.ctrlKey, event.altKey, event.shiftKey].filter(Boolean).length > 1) return
  if (event.code === 'Escape' && document.body.classList.contains('big')) { zoom(); return }
  if (/^(INPUT|TEXTAREA|SELECT)$/.test(event.target.tagName)) return
  if (/^(Digit|Numpad)[0-9]$/.test(event.code)) {
    const group = event.ctrlKey ? 0 : event.shiftKey ? 1 : event.altKey ? 2 : state.group
    const note = groups[group][(Number(event.code.at(-1)) + 9) % 10]
    if (note) {
      event.preventDefault()
      wakeAudio()
      activate('note', { note, group, autoplay: true })
    }
    return
  }
  if (event.ctrlKey || event.shiftKey || event.altKey) return
  if (event.code === 'Space' && !event.target.closest('button')) { event.preventDefault(); play() }
  if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
    event.preventDefault()
    const notes = groups[state.group]
    const index = notes.indexOf(state.note)
    const note = notes[(index + (event.key === 'ArrowRight' ? 1 : -1) + notes.length) % notes.length]
    wakeAudio()
    activate('note', { note, group: state.group, autoplay: true })
  }
})

setupRenderer()
activate('note', { note: 60, group: 0 })
