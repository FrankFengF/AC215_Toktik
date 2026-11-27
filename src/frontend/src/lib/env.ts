// What the browser can do. The grain effects need WebGL2; without it they show a still CSS stand-in.
let webgl2: boolean | null = null; // checked once per page load

export function hasWebGL2(): boolean {
  if (webgl2 === null) {
    try {
      webgl2 = document.createElement("canvas").getContext("webgl2") !== null;
    } catch {
      webgl2 = false;
    }
  }
  return webgl2;
}
