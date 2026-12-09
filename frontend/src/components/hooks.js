import { useEffect, useRef } from "react";

/** Run `fn` now and then every `ms` milliseconds while `active` is true. */
export function usePolling(fn, ms, active = true) {
  const saved = useRef(fn);
  useEffect(() => {
    saved.current = fn;
  });
  useEffect(() => {
    if (!active) return undefined;
    let stop = false;
    const tick = () => {
      if (!stop) saved.current();
    };
    tick();
    const id = setInterval(tick, ms);
    return () => {
      stop = true;
      clearInterval(id);
    };
  }, [ms, active]);
}
