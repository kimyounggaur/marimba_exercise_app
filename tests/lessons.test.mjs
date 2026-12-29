import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync, existsSync } from 'node:fs'
import { LESSONS, MODELS, clipDetails, clipName, midiToName, noteToMidi } from '../src/lessons.js'
import audioFiles from '../src/audio-files.json' with { type: 'json' }

function glbJson(path) {
  const buffer = readFileSync(path)
  assert.equal(buffer.toString('ascii', 0, 4), 'glTF')
  assert.equal(buffer.readUInt32LE(8), buffer.length)
  return JSON.parse(buffer.toString('utf8', 20, 20 + buffer.readUInt32LE(12)))
}

const assets = Object.fromEntries(Object.entries(MODELS).map(([key, path]) => [key, glbJson('public/' + path)]))

test('수업마다 실제 모델에 연결된 동작이 있고 필요한 음원이 있다', () => {
  for (const lesson of LESSONS) {
    const variants = lesson.variants?.map(([value]) => value) || [null]
    const hands = lesson.handed ? ['L', 'R'] : ['R']
    const notes = lesson.id === 'note' ? Array.from({ length: 25 }, (_, i) => 60 + i) : [60]
    for (const variant of variants) for (const hand of hands) for (const midi of notes) {
      const name = clipName(lesson, { midi, hand, variant })
      const animation = assets[lesson.model].animations.find(item => item.name === name)
      assert.ok(animation, lesson.id + ': ' + name)
      const clip = clipDetails(lesson, name)
      if (!lesson.still) assert.ok(clip.seconds > 0, name + ' has a duration')
      for (const strike of clip.strikes || []) {
        assert.ok(strike.time >= 0 && strike.time <= clip.seconds, name + ' strike is in range')
        const strikeMidi = noteToMidi(strike.note)
        assert.ok(audioFiles[strikeMidi], name + ' sample for ' + strike.note)
        assert.ok(existsSync('public/' + audioFiles[strikeMidi]), name + ' sample file exists')
      }
    }
  }
})

test('25음의 음 이름이 옥타브를 포함해 정확하게 왕복한다', () => {
  for (let midi = 60; midi <= 84; midi++) assert.equal(noteToMidi(midiToName(midi)), midi)
  assert.equal(noteToMidi('C4'), 60)
  assert.equal(noteToMidi('F#5'), 78)
  assert.equal(noteToMidi('C6'), 84)
})

test('음계와 동시에 치는 음을 타격 시각별로 보존한다', () => {
  const scale = clipDetails(LESSONS.find(item => item.id === 'scale'), 's16_scale')
  assert.equal(scale.strikes.length, 16)
  assert.deepEqual(scale.strikes.slice(0, 3).map(hit => hit.note), ['C4', 'D4', 'E4'])
  const two = clipDetails(LESSONS.find(item => item.id === 'double'), 's21_double')
  assert.deepEqual(two.strikes.filter(hit => hit.time === .5).map(hit => hit.note).sort(), ['C4', 'E4'])
  const four = clipDetails(LESSONS.find(item => item.id === 'fourDouble'), 'double_vertical')
  assert.deepEqual(four.strikes.filter(hit => hit.time === .5).map(hit => hit.note).sort(), ['C4', 'E4', 'E5', 'G5'])
})
