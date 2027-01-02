import { benchmarkPlugin } from "./benchmark";
import { bgeZhPlugin } from "./bge-zh";
import { campplusPlugin } from "./campplus";
import { cedTinyPlugin } from "./ced-tiny";
import { chotuTtsPlugin } from "./chotu-tts";
import { chronosBoltPlugin } from "./chronos-bolt";
import { depthAnythingPlugin } from "./depth-anything";
import { docRagPlugin } from "./doc-rag";
import { ettinPlugin } from "./ettin";
import { glossaPlugin } from "./glossa";
import { gtcrnPlugin } from "./gtcrn";
import { minilmRerankerPlugin } from "./minilm-reranker";
import { mobilesamPlugin } from "./mobilesam";
import { modnetPlugin } from "./modnet";
import { moonshineTinyPlugin } from "./moonshine-tiny";
import { openmedPiiPlugin } from "./openmed-pii";
import { openWakeWordPlugin } from "./openwakeword";
import { opusMtPlugin } from "./opus-mt";
import { ppOcrv5Plugin } from "./pp-ocrv5";
import { realesrganPlugin } from "./realesrgan";
import { rtmposePlugin } from "./rtmpose";
import { sileroVadPlugin } from "./silero-vad";
import { smartTurnPlugin } from "./smart-turn";
import { smollm2Plugin } from "./smollm2";
import { smolvlmPlugin } from "./smolvlm";
import { snacPlugin } from "./snac";
import { tinyAsrPlugin } from "./tinyasr";
import { tinyclipPlugin } from "./tinyclip";
import { tinystoriesPlugin } from "./tinystories";
import type { ZooModelPlugin } from "./types";
import { voiceAgentPlugin } from "./voice-agent";
import { yoloxNanoPlugin } from "./yolox-nano";
import { yunetPlugin } from "./yunet";

/**
 * Single source of truth for every model plugin in Tensa-Zoo Studio.
 * Adding a new edge model is a one-line import + append here.
 */
export const ZOO_PLUGINS: readonly ZooModelPlugin[] = [
  benchmarkPlugin,
  voiceAgentPlugin,
  docRagPlugin,
  chotuTtsPlugin,
  tinyAsrPlugin,
  moonshineTinyPlugin,
  openWakeWordPlugin,
  sileroVadPlugin,
  gtcrnPlugin,
  smartTurnPlugin,
  campplusPlugin,
  cedTinyPlugin,
  snacPlugin,
  bgeZhPlugin,
  minilmRerankerPlugin,
  openmedPiiPlugin,
  ettinPlugin,
  smollm2Plugin,
  smolvlmPlugin,
  glossaPlugin,
  opusMtPlugin,
  tinystoriesPlugin,
  chronosBoltPlugin,
  modnetPlugin,
  yoloxNanoPlugin,
  yunetPlugin,
  rtmposePlugin,
  depthAnythingPlugin,
  tinyclipPlugin,
  mobilesamPlugin,
  realesrganPlugin,
  ppOcrv5Plugin,
];

export function findPlugin(id: string): ZooModelPlugin | undefined {
  return ZOO_PLUGINS.find((p) => p.id === id);
}
