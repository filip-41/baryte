// Runs scripts off the main thread so a long command can be stopped by terminating the worker.
// Posts each command as it starts and ends so a stopped run still shows earlier results.

import { execute } from './shell.js';

let module = null;

self.onmessage = ({ data: msg }) => {
  if (msg.type === 'init') {
    module = msg.module;
    return;
  }
  try {
    execute(module, msg.script, msg.files, msg.limits, (step) => self.postMessage({ ...step, id: msg.id }));
    self.postMessage({ type: 'done', id: msg.id });
  } catch (err) {
    self.postMessage({ type: 'failed', id: msg.id, message: String(err?.message ?? err) });
  }
};
