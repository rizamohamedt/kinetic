// Single-photo view synthesis for the static site. Both renderers operate locally.
import { strToU8, zipSync } from 'fflate'
import * as gifenc from 'gifenc'

const { GIFEncoder, quantize, applyPalette } = gifenc.GIFEncoder
  ? gifenc
  : gifenc.default

const W = 128,
  C = 63.5,
  F = 104,
  N = W * W
const FPS = 20,
  LAST = 80,
  HALF = LAST / 2
const clip = (x, hi = 1) => Math.max(0, Math.min(x, hi))
const mirror = (i) => Math.min(i, LAST - i)

function readImage(encoded) {
  if (
    typeof encoded !== 'string' ||
    !encoded.length ||
    encoded.length > 14_667_000
  )
    throw new Error('Choose a JPEG, PNG or WebP photo up to 11 MB.')
  let data
  try {
    data = atob(encoded.replace(/^data:image\/(?:jpeg|png|webp);base64,/i, ''))
  } catch {
    throw new Error('Could not read this photo.')
  }
  if (data.length > 11_000_000) throw new Error('Choose a photo up to 11 MB.')
  const type = data.startsWith('\xff\xd8\xff')
    ? 'image/jpeg'
    : data.startsWith('\x89PNG\r\n\x1a\n')
      ? 'image/png'
      : data.startsWith('RIFF') && data.slice(8, 12) === 'WEBP'
        ? 'image/webp'
        : null
  if (!type) throw new Error('Choose a JPEG, PNG or WebP photo.')
  const bytes = new Uint8Array(data.length)
  for (let i = 0; i < data.length; i++) bytes[i] = data.charCodeAt(i)
  return new Blob([bytes], { type })
}

async function openPhoto(encoded, ctx) {
  const url = URL.createObjectURL(readImage(encoded))
  try {
    const photo = new Image()
    photo.src = url
    try {
      await photo.decode()
    } catch {
      throw new Error('This image could not be decoded. Try a different photo.')
    }
    if (photo.naturalWidth * photo.naturalHeight > 24_000_000)
      throw new Error('Use a photo up to 24 megapixels.')
    ctx.fillStyle = '#fff'
    ctx.fillRect(0, 0, W, W)
    ctx.imageSmoothingQuality = 'high'
    ctx.drawImage(photo, 0, 0, W, W)
    return ctx.getImageData(0, 0, W, W).data
  } finally {
    URL.revokeObjectURL(url)
  }
}

// Match the virtual camera in the desktop demo. The return retraces the path.
function pose(route, amount, i) {
  const move = amount * Math.sin((Math.PI * mirror(i)) / LAST) ** 2
  const yaw = move * (route === 'pan' ? 0.86 : route === 'orbit' ? 0.43 : 0)
  const pitch = route === 'tilt' ? move * 0.6 : 0
  const c = Math.cos(yaw),
    s = Math.sin(yaw),
    h = Math.cos(pitch),
    t = Math.sin(pitch)
  const x = route === 'orbit' ? -s : 0
  const z = route === 'orbit' ? 1 - c : route === 'push' ? move * 0.32 : 0
  return [
    [c, s * t, s * h, x],
    [0, h, -t, 0],
    [-s, c * t, c * h, z],
    [0, 0, 0, 1],
  ]
}

// Two separable box passes give a soft background for newly revealed areas.
function soften(data, radius, channels) {
  let src = data
  for (const step of [1, W]) {
    const dst = new Float32Array(src.length)
    for (let row = 0; row < W; row++) {
      const start = step === 1 ? row * W : row
      for (let k = 0; k < channels; k++) {
        const at = (x) => src[(start + step * clip(x, W - 1)) * channels + k]
        let sum = 0
        for (let x = -radius; x <= radius; x++) sum += at(x)
        for (let x = 0; x < W; x++) {
          dst[(start + step * x) * channels + k] = sum / (2 * radius + 1)
          sum += at(x + radius + 1) - at(x - radius)
        }
      }
    }
    src = dst
  }
  return src
}

function scene(image, mode) {
  const small = soften(image, 3, 4)
  const soft = soften(soften(small, 9, 4), 9, 4)
  if (mode === 'plane') return { image, small, soft }
  // A soft near layer favors the center and lower foreground. Local color
  // contrast makes weak silhouettes more distinct. These are depth priors.
  const rho = new Float32Array(N)
  for (let p = 0; p < N; p++) {
    const x = ((p % W) - C) / 44,
      y = ((p >> 7) - 70) / 52
    const center = 1 / (1 + x ** 4 + y ** 4)
    const floor = clip(y + 0.14)
    let contrast = 0
    for (let k = p * 4; k < p * 4 + 3; k++)
      contrast += Math.abs(image[k] - soft[k])
    const near = clip(center * (0.92 + 0.22 * clip(contrast / 95)))
    const distant = 0.36 + 0.57 * floor
    rho[p] = distant + (1 - distant) * near
  }
  return { image, small, soft, depth: soften(soften(rho, 6, 1), 6, 1) }
}

function sample(src, j, dx, dy, stride) {
  const lower = j + W * stride
  return (
    (1 - dy) * (src[j] + dx * (src[j + stride] - src[j])) +
    dy * (src[lower] + dx * (src[lower + stride] - src[lower]))
  )
}

function render({ image, small, soft, depth }, [a, b, c], out) {
  for (let y = 0; y < W; y++) {
    const v = (y - C) / F
    for (let x = 0; x < W; x++) {
      // Rotate the target ray into the first camera. Intersect a plane
      // with source-space inverse depth rho at the reprojected point.
      const u = (x - C) / F
      const z = c[0] * u + c[1] * v + c[2]
      const rx = (a[0] * u + a[1] * v + a[2]) / z
      const ry = (b[1] * v + b[2]) / z
      const px = C + F * rx,
        py = C + F * ry
      const tx = F * (a[3] - c[3] * rx),
        ty = -F * c[3] * ry
      let sx = px + tx,
        sy = py + ty
      if (depth && (a[3] || c[3])) {
        for (let step = 0; step < 3; step++) {
          const xx = clip(sx, W - 1),
            yy = clip(sy, W - 1)
          const ix = Math.min(W - 2, xx | 0),
            iy = Math.min(W - 2, yy | 0)
          const rho = sample(depth, iy * W + ix, xx - ix, yy - iy, 1)
          sx = px + tx * rho
          sy = py + ty * rho
        }
      }
      // Extrapolate a narrow strip from edge pixels. As uncertainty grows,
      // blend toward a low frequency estimate, avoiding hard black borders.
      const d = Math.max(0, -sx, -sy, sx - W + 1, sy - W + 1)
      sx = clip(sx, W - 1)
      sy = clip(sy, W - 1)
      const ix = Math.min(W - 2, sx | 0),
        iy = Math.min(W - 2, sy | 0)
      const start = 4 * (iy * W + ix),
        offset = 4 * (y * W + x)
      const fade = 1 - 1 / (1 + (d * d) / 5)
      const blend = d / (d + 9)
      for (let k = 0; k < 3; k++) {
        const j = start + k
        let value = sample(image, j, sx - ix, sy - iy, 4)
        if (d) {
          const local = sample(small, j, sx - ix, sy - iy, 4)
          const broad = sample(soft, j, sx - ix, sy - iy, 4)
          value += fade * (local + blend * (broad - local) - value)
        }
        out[offset + k] = value
      }
      out[offset + 3] = 255
    }
  }
}

function png(canvas) {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) =>
        blob ? resolve(blob) : reject(new Error('PNG export failed.')),
      'image/png',
    )
  })
    .then((blob) => blob.arrayBuffer())
    .then((buf) => new Uint8Array(buf))
}

// Use one shared palette to avoid animation flicker. The archive preserves
// the original rendered colors in lossless PNGs, independent of GIF encoding.
function paletteFor(frames) {
  // An odd stride samples the full image without aligning with tile edges.
  const colors = new Uint8Array(6144 * 4)
  for (let i = 0; i < colors.length / 4; i++) {
    const j = (i * 1009) % N
    const image = frames[i % frames.length]
    colors.set(image.subarray(j * 4, j * 4 + 4), i * 4)
  }
  const palette = quantize(colors, 256)
  if (palette.length === 1) palette.push(palette[0].slice())
  return palette
}

/** Returns two blob URLs. Revoke both on replacement or when closing the view. */
export async function browserPredict({
  image,
  route,
  amount,
  mode = 'layers',
}) {
  if (!['pan', 'tilt', 'orbit', 'push'].includes(route))
    throw new Error('Select a camera path.')
  if (!Number.isFinite(amount) || amount < 0.05 || amount > 1)
    throw new Error('Motion out of range.')
  if (!['plane', 'layers'].includes(mode))
    throw new Error('Select a browser renderer.')
  const canvas = document.createElement('canvas')
  canvas.width = canvas.height = W
  const ctx = canvas.getContext('2d', {
    willReadFrequently: true,
    alpha: false,
  })
  if (!ctx) throw new Error('Canvas rendering is unavailable in this browser.')
  const first = await openPhoto(image, ctx)
  const source = scene(first, mode)
  const c2w = Array.from({ length: LAST + 1 }, (_, i) => pose(route, amount, i))
  const K = c2w.map(() => [
    [F, 0, C],
    [0, F, C],
    [0, 0, 1],
  ])
  const camera = {
    c2w,
    K,
    route,
    amount,
    method: 'browser-' + mode,
    fps: FPS,
    assumed_intrinsics: true,
  }
  const files = { 'camera.json': strToU8(JSON.stringify(camera)) }
  const rgba = new Uint8ClampedArray((HALF + 1) * N * 4)
  const frames = Array.from({ length: HALF + 1 }, (_, i) =>
    rgba.subarray(i * N * 4, (i + 1) * N * 4),
  )
  frames[0].set(first)
  const images = []
  // Render in small batches, letting the canvas encode PNG snapshots in
  // parallel. Yield between batches so the page can handle input and paint.
  for (let base = 0; base <= HALF; base += 10) {
    const batch = []
    for (let i = base; i < Math.min(HALF + 1, base + 10); i++) {
      if (i) render(source, c2w[i], frames[i])
      ctx.putImageData(new ImageData(frames[i], W, W), 0, 0)
      batch.push(png(canvas))
    }
    images.push(...(await Promise.all(batch)))
  }
  const palette = paletteFor(frames)
  // A single color lookup table maps all 41 unique views consistently.
  const indexed = applyPalette(rgba, palette)
  const gif = GIFEncoder()
  for (let i = 0; i <= LAST; i++) {
    const j = mirror(i)
    gif.writeFrame(indexed.subarray(j * N, (j + 1) * N), W, W, {
      palette: i === 0 ? palette : null,
      delay: 1000 / FPS,
      repeat: 0,
    })
    if (i % 16 === 0) await new Promise((resolve) => setTimeout(resolve, 0))
  }
  gif.finish()
  for (let i = 0; i <= LAST; i++)
    files['frames/' + String(i).padStart(5, '0') + '.png'] = images[mirror(i)]
  const archive = zipSync(files, { level: 0 })
  return {
    preview: URL.createObjectURL(
      new Blob([gif.bytesView()], { type: 'image/gif' }),
    ),
    download: URL.createObjectURL(
      new Blob([archive], { type: 'application/zip' }),
    ),
  }
}
