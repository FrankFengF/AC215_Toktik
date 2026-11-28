// Resolve (or reject) like `p`, but never sooner than `ms` from now. The loading card uses it so it
// does not flash for one frame when the API answers instantly (MODEL_MODE=mock).
export function atLeast<T>(p: Promise<T>, ms: number): Promise<T> {
  const wait = new Promise<void>((resolve) => setTimeout(resolve, ms));
  return Promise.allSettled([p, wait]).then(([result]) => {
    if (result.status === "fulfilled") return result.value;
    throw result.reason;
  });
}
