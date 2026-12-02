export function extractSignalFromImageData(imageData, durationSeconds, sampleRate = 360) {
  const { data, width, height } = imageData;
  if (!width || !height || data.length !== width * height * 4) {
    throw new Error("The selected image area is empty or could not be read.");
  }
  if (!Number.isFinite(durationSeconds) || durationSeconds < 1 || durationSeconds > 60) {
    throw new Error("Enter the time span shown in the selected area (1–60 seconds).");
  }

  const trace = new Float64Array(width);
  const valid = new Uint8Array(width);
  let validColumns = 0;

  for (let x = 0; x < width; x += 1) {
    let yTotal = 0;
    let matches = 0;
    for (let y = 0; y < height; y += 1) {
      const offset = (y * width + x) * 4;
      const red = data[offset];
      const green = data[offset + 1];
      const blue = data[offset + 2];
      const brightness = (red * 299 + green * 587 + blue * 114) / 1000;
      const colorSpread = Math.max(red, green, blue) - Math.min(red, green, blue);
      if (data[offset + 3] > 128 && brightness < 140 && colorSpread < 100) {
        yTotal += y;
        matches += 1;
      }
    }
    if (matches > 0) {
      trace[x] = yTotal / matches;
      valid[x] = 1;
      validColumns += 1;
    }
  }

  if (validColumns / width < 0.2) {
    throw new Error("Could not trace enough of the ECG. Crop tightly around one dark waveform.");
  }

  const previous = new Int32Array(width);
  const next = new Int32Array(width);
  let nearest = -1;
  for (let x = 0; x < width; x += 1) {
    if (valid[x]) nearest = x;
    previous[x] = nearest;
  }
  nearest = -1;
  for (let x = width - 1; x >= 0; x -= 1) {
    if (valid[x]) nearest = x;
    next[x] = nearest;
  }
  for (let x = 0; x < width; x += 1) {
    if (valid[x]) continue;
    const left = previous[x];
    const right = next[x];
    if (left < 0) trace[x] = trace[right];
    else if (right < 0) trace[x] = trace[left];
    else {
      const fraction = (x - left) / (right - left);
      trace[x] = trace[left] + (trace[right] - trace[left]) * fraction;
    }
  }

  const outputLength = Math.round(durationSeconds * sampleRate);
  return Array.from({ length: outputLength }, (_, index) => {
    const x = (index / Math.max(1, outputLength - 1)) * (width - 1);
    const left = Math.floor(x);
    const right = Math.min(width - 1, left + 1);
    const fraction = x - left;
    const y = trace[left] + (trace[right] - trace[left]) * fraction;
    return (height / 2 - y) / height;
  });
}
