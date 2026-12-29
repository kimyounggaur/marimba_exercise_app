import manifest from './manifest.json' with { type: 'json' }
import noteClips from './note-clips.json' with { type: 'json' }
import fourClips from './four-clips.json' with { type: 'json' }

export const LESSONS = [
  { id: 'note', section: '음 익히기', title: '한 음 치기', description: '음판의 가운데를 치고 말렛을 자연스럽게 들어 올려요.', model: 'basic', handed: true },
  { id: 'stand', section: '자세와 잡기', title: '선 자세', description: '악기 앞에 편안하게 서서 어깨와 손목의 힘을 풀어요.', model: 'basic', clip: 's02_stand', still: true, camera: 'posture' },
  { id: 'step', section: '자세와 잡기', title: '옆으로 이동', description: '먼 음을 향할 때 작은 옆걸음으로 몸을 함께 옮겨요.', model: 'basic', clip: 's04_step', camera: 'posture' },
  { id: 'grip', section: '자세와 잡기', title: '두 말렛 잡기', description: '엄지와 검지로 자루를 받치고 나머지 손가락으로 가볍게 감싸요.', model: 'grip', still: true, camera: 'grip', variants: [['grip_mid', '보통'], ['grip_close', '좁게'], ['grip_wide', '넓게']] },
  { id: 'alternate', section: '두 말렛 연습', title: '양손 교대', description: '같은 음판에서 두 손이 번갈아 치고 다음 손이 준비해요.', model: 'basic', clip: 's14_alt_', handed: true },
  { id: 'scale', section: '두 말렛 연습', title: '음계', description: '가온 도에서 높은 도까지 두 손을 번갈아 올리고 내려와요.', model: 'play', clip: 's16_scale' },
  { id: 'leap', section: '두 말렛 연습', title: '도약', description: '도와 솔 사이의 거리를 눈으로 확인하고 손을 옮겨요.', model: 'play', clip: 's17_leap' },
  { id: 'cross', section: '두 말렛 연습', title: '교차', description: '한 손이 다른 손 위로 지나갈 공간을 확보하며 연주해요.', model: 'play', clip: 's19_cross' },
  { id: 'double', section: '두 말렛 연습', title: '동시 타격', description: '두 말렛이 서로 다른 두 음판에 같은 순간 닿아요.', model: 'play', clip: 's21_double' },
  { id: 'roll', section: '두 말렛 연습', title: '롤', description: '두 손을 낮게 번갈아 움직이고 마지막에 자연스럽게 멈춰요.', model: 'play', clip: 's22_roll_', handed: true },
  { id: 'fourGrip', section: '네 말렛 연습', title: '스티븐스 그립', description: '각 손의 두 말렛을 잡고 음정에 따라 간격을 살펴봐요.', model: 'four', still: true, camera: 'four', variants: [['grip_2', '2도'], ['grip_3', '3도'], ['grip_4', '4도'], ['grip_5', '5도'], ['grip_6', '6도']], defaultVariant: 'grip_5' },
  { id: 'fourDouble', section: '네 말렛 연습', title: '함께 치기', description: '네 말렛을 함께 내려 간격이 달라지는 모습을 살펴봐요.', model: 'four', clip: 'double_vertical', camera: 'four' },
  { id: 'fourSingle', section: '네 말렛 연습', title: '한 자루만 치기', description: '한 손에서 한 말렛이 치는 동안 다른 말렛은 축이 돼요.', model: 'four', clip: 'single_independent_', handed: true, camera: 'four' },
  { id: 'fourAlternate', section: '네 말렛 연습', title: '한 손 번갈아 치기', description: '한 손의 안쪽과 바깥쪽 말렛을 한 번씩 번갈아 쳐요.', model: 'four', clip: 'single_alternating_', handed: true, camera: 'four' },
  { id: 'fourLateral', section: '네 말렛 연습', title: '이어 치기', description: '한 손의 한 동작으로 두 말렛이 차례로 음판에 닿아요.', model: 'four', clip: 'double_lateral_', handed: true, camera: 'four' }
]

export const MODELS = {
  basic: 'models/marimba_25notes_study.glb',
  grip: 'models/marimba_1_grip_web.glb',
  play: 'models/marimba_3_play_web.glb',
  four: 'models/marimba_4_four_web.glb'
}

export function clipName(lesson, { midi, hand, variant }) {
  if (lesson.id === 'note') return 'note_' + midiToName(midi).replace('#', 's') + '_' + hand
  if (lesson.variants) return variant || lesson.defaultVariant || lesson.variants[0][0]
  return lesson.clip + (lesson.handed ? hand : '')
}

export function clipDetails(lesson, name) {
  if (lesson.model === 'four') {
    const source = fourClips[name]
    if (!source) throw new Error('Missing clip metadata: ' + name)
    return { ...source, seconds: source.length || 0, strikes: source.strikes || [], steps: source.steps || [] }
  }
  const source = lesson.id === 'note' || lesson.model === 'basic'
    ? noteClips[name]
    : lesson.model === 'play' ? manifest.glb.play.clips[name] : undefined
  return source || { seconds: 0, strikes: [], steps: [] }
}

export function midiToName(midi) {
  return ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'][midi % 12] + (Math.floor(midi / 12) - 1)
}

export function noteToMidi(name) {
  const m = /^([A-G])(#?)(-?\d+)$/.exec(name)
  if (!m) throw new Error('Invalid note: ' + name)
  return (Number(m[3]) + 1) * 12 + ({ C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 }[m[1]]) + (m[2] ? 1 : 0)
}
