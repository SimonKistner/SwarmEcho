"""Browser inspector for evaluations of a single checkpoint."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import mimetypes
import re
import secrets
import threading
import urllib.parse
import webbrowser
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import yaml
from swarmecho.core.compatibility import canonical_marker, resolve_map_file
from swarmecho.thesis_inspector.preferences import model_sizes_path, read_model_sizes, save_model_sizes

from swarmecho.training.artifacts import load_eval_info_csv, parse_checkpoint_update
from swarmecho.visualize.replay import load_replay
from swarmecho.visualize.replay_path import cached_route, compute_and_cache, source_stamp
from swarmecho.visualize.inspector_metadata import artifact_configuration, inspector_run_name


HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>SwarmEcho Thesis Inspector</title>
<script src="https://cdn.plot.ly/plotly-3.0.1.min.js"></script>
<style>
:root{color-scheme:dark;--bg:#090e18;--panel:#111a2a;--line:#26344d;--cyan:#22d3ee;--text:#e5eefc;--muted:#91a4c3;--heat-chain:#4ade80;--heat-delivered:#60a5fa;--heat-visual:#fcd34d;--heat-missed:#fb7185}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px Inter,system-ui,sans-serif;overflow:hidden;display:grid;grid-template-rows:auto minmax(0,1fr);height:100vh}
header{display:grid;grid-template-columns:230px minmax(0,1fr) 310px;grid-template-rows:40px 37px auto auto;align-items:center;background:#0d1523;border-bottom:1px solid var(--line)}
h1{font-size:18px;margin:0;letter-spacing:.04em}.tag{color:var(--cyan);font-weight:700}.meta{color:var(--muted)}
#layout{display:grid;grid-template-columns:230px minmax(0,1fr) 310px}#mainView{display:grid;grid-template-rows:minmax(0,2fr) minmax(0,1fr);min-width:0;min-height:0}#mainView.plots-hidden{grid-template-rows:minmax(0,1fr)}#scene{min-width:0;min-height:0}#rewardPlots{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));grid-template-rows:auto minmax(0,1fr);column-gap:8px;min-width:0;min-height:0;padding:5px 8px 7px;border-top:1px solid var(--line);background:#0c1422}.reward-plots-head{grid-column:1/-1;display:flex;align-items:center;justify-content:space-between;gap:12px;min-width:0;font-size:11px;color:var(--muted)}#rewardPlotLegend{display:flex;flex-wrap:wrap;gap:3px 12px;justify-content:flex-end}.reward-key{white-space:nowrap}.reward-key i{display:inline-block;width:12px;height:2px;vertical-align:middle;margin-right:5px}.reward-chart{min-width:0;min-height:0}.reward-unavailable{align-self:center;text-align:center;color:var(--muted);font-size:13px}.panel{padding:18px;background:var(--panel);border-left:1px solid var(--line);overflow:auto}
.reward-plots-head{order:-1}#absoluteRewardPlot{order:1}.reward-debug-panel{order:2;display:grid;grid-template-rows:auto minmax(0,1fr) auto;min-width:0;min-height:0}.reward-debug-controls{display:flex;flex-wrap:wrap;align-items:center;gap:5px 12px;padding:4px 0;font-size:11px;color:var(--muted)}.reward-debug-controls label{display:flex;align-items:center;gap:5px}.reward-debug-controls select{width:auto;max-width:100%;padding:3px 5px;font-size:11px}#rewardComponentLegend{display:flex;flex-wrap:wrap;gap:4px 12px;max-height:55px;overflow:auto;padding:3px 6px;font-size:10px;color:var(--muted)}#rewardComponentLegend .reward-key i{height:8px;width:10px;border-radius:2px}
.card{padding:14px;margin-bottom:12px;background:#0c1422;border:1px solid var(--line);border-radius:10px}.label{font-size:11px;text-transform:uppercase;color:var(--muted);letter-spacing:.1em;margin-bottom:8px}
.value{font-size:24px;font-weight:750}.row{display:flex;justify-content:space-between;gap:12px;margin:7px 0;color:var(--muted)}.row b{color:var(--text)}
#layout{grid-template-columns:clamp(360px,33vw,470px) minmax(0,1fr) 280px;min-height:0}
#buildingPanel{display:grid;grid-template-columns:minmax(140px,.9fr) minmax(180px,1.1fr);align-content:start;align-items:start;gap:12px;padding:12px;min-width:0}
#buildingPanel .card{margin-bottom:12px;padding:12px;min-width:0}#buildingPanel .value{font-size:21px;overflow-wrap:anywhere}#buildingPanel .row{font-size:12px;gap:6px}#episodeColumn,#contextColumn{min-width:0}
#buildingPanel.no-episode{grid-template-columns:1fr}#buildingPanel.no-episode #episodeColumn{display:none}
.configuration-values{margin:0;font-size:12px}.configuration-values dt{color:var(--muted);margin-top:12px}.configuration-values dd{margin:4px 0 0;line-height:1.5;overflow-wrap:anywhere}.configuration-note{font-size:11px;line-height:1.5;margin:14px 0 0}
@media(max-width:1100px){#layout{grid-template-columns:360px minmax(0,1fr) 240px}.panel{padding:12px}}
button{border:1px solid #325173;background:#15253a;color:var(--text);padding:8px 12px;border-radius:7px;cursor:pointer}button:hover{border-color:var(--cyan)}
.loading{display:inline-flex;align-items:center;gap:7px;color:var(--muted);white-space:nowrap}.loading.hidden{display:none}.spinner{width:13px;height:13px;border:2px solid #34506f;border-top-color:var(--cyan);border-radius:50%;animation:spin .8s linear infinite}@keyframes spin{to{transform:rotate(360deg)}}
input[type=range]{width:100%;accent-color:var(--cyan)}select,input[type=text]{width:100%;background:#15253a;color:var(--text);border:1px solid #325173;padding:8px;border-radius:7px}.hidden{display:none!important}
.controls{display:flex;gap:8px;margin-bottom:10px}.layer-control{display:flex;justify-content:space-between;gap:8px;align-items:center}.opacity-value{color:var(--muted);font-size:12px}.opacity-control{display:block;margin:4px 0 8px}.legend span{display:block;margin:7px 0}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:7px}
#baseLinkColors{border:0;margin:12px 0;padding:0;min-width:0}#baseLinkColors legend{font-size:13px;padding:0;margin-bottom:5px}
.base-color-options{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:4px}
.base-color-options label{position:relative;text-align:center;padding:5px 0;border:1px solid var(--line);border-radius:5px;cursor:pointer}
.base-color-options label:has(:checked){border-color:var(--replay-base-link);background:#243148}
.base-color-options label:focus-within{outline:2px solid white;outline-offset:1px}.base-color-options input{position:absolute;opacity:0;width:1px;height:1px}
.line-key{display:inline-block;width:24px;vertical-align:middle;border-top:2px solid;margin-right:6px}.line-key.chain{border-top-width:4px}
.base-color-options .line-key{display:block;width:24px;margin:2px auto 5px}
.agreement-buttons{display:flex;flex-wrap:wrap;gap:6px}.agreement-buttons button{padding:6px 9px;font-size:12px}.agreement-buttons button.selected{border-color:var(--cyan);background:#16445a;color:#fff}.stat-row{display:grid;grid-template-columns:1fr auto;align-items:baseline;gap:10px;margin:7px 0}.stat-row>span{color:var(--muted)}.stat-row b{display:grid;grid-template-columns:4ch auto;gap:5px;color:var(--text);min-width:90px;text-align:right;white-space:nowrap}.stat-row b span:first-child{text-align:right}.stat-row b span:last-child{color:var(--muted);font-weight:400}
.heatmap-divider{border:0;border-top:1px solid var(--line);margin:16px 0}.heatmap-category{display:flex;align-items:center;gap:7px;margin:8px 0}.heatmap-category input,.heatmap-category .dot{margin:0}
.known-list{display:grid;gap:6px}.known-item{width:100%;font:inherit;text-align:left;color:#a7c8f2;background:#0c1422;border:1px solid rgba(96,165,250,.45);border-radius:7px;padding:7px 10px;pointer-events:none}.known-item.known{color:var(--text);border-color:var(--replay-target-accent);background:color-mix(in srgb,var(--replay-target-accent) 18%,transparent);box-shadow:0 0 0 1px color-mix(in srgb,var(--replay-target-accent) 30%,transparent)}
.known-item:has(.dwell-indicator:not([hidden])){display:flex;align-items:center;gap:6px;justify-content:space-between}.known-item[hidden]{display:none}.dwell-indicator{flex-shrink:0;line-height:0}
#artifactPicker{position:relative;min-width:180px;width:min(440px,32vw)}#artifactPicker summary{cursor:pointer;padding:9px 12px;border:1px solid #325173;border-radius:7px;background:#15253a;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.artifact-popover{position:absolute;top:calc(100% + 8px);left:0;display:block;width:min(520px,calc(100vw - 245px));background:#0c1422;border:1px solid #39516e;border-radius:10px;box-shadow:0 18px 45px #0009;z-index:1000;max-height:65vh;overflow:auto;padding:8px}.artifact-entry{display:flex;align-items:center;justify-content:space-between;gap:10px;width:100%;margin:3px 0;text-align:left;overflow-wrap:anywhere}.artifact-entry.selected{background:#204457;border-color:#22d3ee}
header h1{grid-column:1;grid-row:1;font-size:14px;padding:0 12px;white-space:nowrap}
.header-selection{grid-column:2;grid-row:1;display:flex;align-items:center;gap:20px;min-width:0;padding-right:16px}
#artifactPicker{flex:0 1 650px;min-width:0;width:min(650px,100%)}#artifactPicker summary{padding:6px 10px;font-size:13px}
.header-refresh{grid-column:3;grid-row:1;display:flex;justify-content:flex-end;gap:6px;padding:0 8px}.header-refresh button{padding:6px 7px;white-space:nowrap;font-size:11px}
.header-status{grid-column:3;grid-row:2;padding:0 16px;text-align:right;font-size:12px;color:var(--muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.header-help{grid-column:1;grid-row:2;padding-left:12px;font-size:11px;color:var(--muted)}
#replayName{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:12px}
.artifact-navigation{grid-column:2;display:flex;justify-self:center;align-items:center;gap:8px;max-width:100%;min-width:0}.category-navigation{grid-row:2}.frame-navigation{grid-row:4;width:min(680px,100%);padding:0 8px;margin:4px 0}.frame-navigation #timeline{flex:1;min-width:70px;margin:0}.frame-navigation #frameSelection{min-width:62px;text-align:right;color:var(--muted);font-size:12px;font-variant-numeric:tabular-nums}.artifact-navigation button{padding:5px 12px}.artifact-navigation .navigation-arrow{min-width:38px;flex:none;margin:0 3px}.navigation-dot{width:7px;height:7px;flex:none;border-radius:50%;background:#52627b}.artifact-navigation[data-active="true"] .navigation-dot{background:var(--cyan);box-shadow:0 0 8px #22d3ee99}
.map-navigation{grid-column:1/-1;grid-row:3;justify-self:center;max-width:calc(100% - 24px);max-height:min(278px,40vh);margin:0 12px 4px;overflow:auto;scrollbar-width:thin;scrollbar-color:#406383 transparent}
.map-navigation[data-active="true"]{box-shadow:inset 2px 0 var(--cyan)}
.map-matrices{display:flex;align-items:flex-start;width:max-content}
.map-matrix{flex:none;border-spacing:4px 2px;font-size:12px;white-space:nowrap}
.map-matrix+.map-matrix{margin-left:8px;padding-left:8px;border-left:1px solid var(--line)}
.map-matrix th{font-weight:600;color:var(--muted);background:#0d1523;padding:3px 8px}
.map-matrix thead th{position:sticky;top:0;z-index:1}
.map-matrix th[scope="row"]{position:sticky;left:0;text-align:left}
.map-matrix td{padding:0;vertical-align:middle}
.map-choice-list{display:flex;gap:4px;align-items:center}
.map-choice{display:inline-flex;align-items:center;border:1px solid #325173;border-radius:6px;background:#15253a}
.map-choice.selected{background:#204457;border-color:var(--cyan)}
.map-choice>button{padding:3px 6px;border:0;background:transparent;white-space:nowrap;font:inherit}
.map-choice>button:hover{background:#ffffff12}
.map-choice>.artifact-star{position:static;transform:none;padding:1px 5px;font-size:15px;line-height:20px}
.map-choice-missing{display:block;text-align:center;color:#7186a4}
@media(max-width:1600px){.map-matrix:not(:only-child) .map-matrix-prefix{display:none}}
button:disabled{opacity:.35;cursor:default}button:disabled:hover{border-color:#325173}.artifact-navigation button[aria-pressed="true"]{background:#204457;border-color:var(--cyan)}
.artifact-columns{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:4px 8px}.artifact-column-title{position:sticky;top:-8px;background:#0c1422;padding:7px 4px;margin-bottom:3px;z-index:1}
.artifact-cell{position:relative;display:flex;min-width:0;align-items:stretch}.artifact-cell .artifact-entry{flex:1;min-width:0;margin:0;font-size:12px;padding:7px 30px 7px 9px;display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}

.artifact-star{position:absolute;right:3px;top:50%;transform:translateY(-50%);padding:3px 5px;border:0;border-radius:4px;background:transparent;color:#91a4c3;font-size:16px;line-height:20px}.artifact-star:hover{background:#ffffff12;color:#fbbf24}.artifact-star:focus-visible{outline:1px solid var(--cyan)}.artifact-star.starred{color:#fbbf24}
@media(max-width:1200px){.header-selection{gap:10px}#replayName{display:none}.header-refresh{gap:6px;padding:0 12px}}
#replayAppearanceCard select{width:100%;margin:3px 0 8px}#replayAppearanceCard label{font-size:13px}#replayAppearanceCard input[type=range]{width:100%;margin:2px 0 7px}#replayAppearanceCard output{font-variant-numeric:tabular-nums;color:var(--text)}#modelSizeStatus{display:block;font-size:12px;margin-top:3px}#modelSizeStatus:empty{display:none}
.target-palettes{border:0;margin:12px 0 0;padding:0;min-width:0}
.target-palettes legend{font-size:13px;padding:0;margin-bottom:5px}
.target-palettes .palette-options{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
.target-palettes label{display:flex;align-items:center;gap:4px;white-space:nowrap;cursor:pointer}
.target-palettes input[type=radio]{margin:0;accent-color:var(--replay-target-accent)}
.target-palettes output{display:block;font:11px monospace}
.target-palettes input[type=range]{appearance:none;display:block;height:16px;background:transparent;cursor:pointer}
.target-palettes input[type=range]::-webkit-slider-runnable-track{height:6px;border-radius:4px;background:var(--palette-ramp)}
.target-palettes input[type=range]::-moz-range-track{height:6px;border-radius:4px;background:var(--palette-ramp)}
.target-palettes input[type=range]::-webkit-slider-thumb{appearance:none;width:14px;height:14px;margin-top:-4px;border-radius:50%;border:2px solid white;box-shadow:0 0 0 1px #111a2a;background:var(--palette-color)}
.target-palettes input[type=range]::-moz-range-thumb{width:11px;height:11px;border-radius:50%;border:2px solid white;background:var(--palette-color)}
</style></head><body>
<dialog id="exportDialog" style="color:var(--text);background:var(--panel);border:1px solid var(--line);border-radius:10px;width:min(480px,90vw);max-height:90vh;overflow-y:auto">
<form id="exportForm"><h2>Export public page</h2><p>Export only this artifact into <b>public-inspector/</b>. Commit and push the export to publish it.</p>
<label>Page name and title <input id="exportSlug" type="text" required readonly pattern="[a-z0-9]+(-[a-z0-9]+)*" maxlength="80"></label>
<label style="display:block;margin-top:12px">Additional artifact name (optional) <input id="exportArtifactName" type="text" maxlength="40" placeholder="deadend-chain"></label>
<p class="meta" style="font-size:12px">Run name and training steps are prefilled. The optional artifact name is appended to both the URL name and page title.</p>
<label style="display:block;margin-top:12px">Section <select id="exportSection"><option value="General">General</option><option value="">Create a new section…</option></select></label>
<label id="exportNewSectionOption" class="hidden" style="display:block;margin-top:12px">New section name <input id="exportNewSection" type="text" maxlength="80" placeholder="B02c experiments"></label>
<label style="display:block;margin-top:12px">Tags <input id="exportTags" type="text" maxlength="400" placeholder="nine agents, static maps, comparison"></label>
<p class="meta" style="font-size:12px">Separate tags with commas. Replay Success/Fail and heatmap success rates are added automatically.</p>
<label style="display:block"><input id="exportIncludeThumbnail" type="checkbox" checked> Include preview of the current 3D view</label>
<img id="exportThumbnail" class="hidden" alt="Preview image for this export" style="display:block;width:100%;max-height:180px;object-fit:cover;border-radius:6px;margin-top:8px">
<p id="exportThumbnailStatus" class="meta" style="font-size:12px" role="status"></p>
<label id="exportPathOption" style="display:block;margin-top:12px"><input id="exportReferencePath" type="checkbox" checked> Precompute reference path</label>
<label style="display:block;margin-top:12px"><input id="exportOverwrite" type="checkbox"> Replace an existing page with this name</label>
<p id="exportStatus" role="status" aria-live="polite"></p><p><a id="exportPreview" class="hidden" target="_blank" rel="noopener" style="color:var(--cyan)">Preview exported page</a></p><div class="controls"><button id="exportSubmit" type="submit">Export</button><button id="exportClose" type="button">Close</button></div>
</form></dialog>
<header id="inspectorHeader">
<h1><span class="tag">SwarmEcho</span> Thesis Inspector</h1>
<div class="header-selection"><select id="replaySelect" hidden aria-hidden="true"></select><details id="artifactPicker"><summary id="artifactPickerButton">Choose an evaluation…</summary><div id="artifactSubmenu" class="artifact-popover"></div></details><span id="replayName" class="meta"></span></div>
<div class="header-refresh"><button id="exportPublic" type="button" disabled>Export public page</button><button id="refreshReplays" type="button" title="Look for new evaluation artifacts in this checkpoint">Refresh checkpoint</button></div>
<span class="header-help">Drag to orbit · scroll to zoom</span>
<div id="categoryNavigation" class="artifact-navigation category-navigation" role="group" aria-label="Heatmap or replay; Up arrow selects this row" data-active="true"><span class="navigation-dot" aria-hidden="true"></span><button id="previousCategory" class="navigation-arrow" title="Heatmap (Left arrow when categories are active)" aria-label="Heatmap category" disabled>←</button><button id="heatmapMode" aria-pressed="false" disabled>Heatmap</button><button id="replayMode" aria-pressed="false" disabled>Replay</button><button id="nextCategory" class="navigation-arrow" title="Replay (Right arrow when categories are active)" aria-label="Replay category" disabled>→</button><span class="navigation-dot" aria-hidden="true"></span></div>
<div id="mapNavigation" class="map-navigation hidden" data-active="false"><div id="mapChoices" class="map-matrices" role="group" aria-label="Evaluations by map and target"></div></div>
<div id="frameNavigation" class="artifact-navigation frame-navigation hidden" role="group" aria-label="Replay frames; Up or Down arrow selects this row" data-active="false"><span class="navigation-dot" aria-hidden="true"></span><button id="previousFrame" class="navigation-arrow" type="button" title="Previous frame (Left arrow when frames are active)" aria-label="Previous frame" disabled>←</button><input id="timeline" type="range" min="0" max="0" value="0" aria-label="Replay frame"><button id="nextFrame" class="navigation-arrow" type="button" title="Next frame (Right arrow when frames are active)" aria-label="Next frame" disabled>→</button><span id="frameSelection">0/0</span><span class="navigation-dot" aria-hidden="true"></span></div>
<div class="header-status"><span id="loading" class="loading hidden" role="status" aria-live="polite"><span class="spinner"></span><span id="loadingText">Loading...</span></span><span id="replayDiscovery" class="meta"></span></div>
</header>
<div id="layout"><aside id="buildingPanel" class="panel" style="border-left:0;border-right:1px solid var(--line)"><div id="episodeColumn"><div id="episodeCard" class="card"><div class="label">Episode</div><div id="status" class="value">Exploring</div><div class="row"><span>Reward</span><b id="reward">—</b></div><div class="row"><span>Coverage</span><b id="coverage">0%</b></div><div class="row"><span>Known agents</span><b id="known">0</b></div><div class="row"><span>Base connected</span><b id="baseConn">0</b></div><div class="label" style="margin-top:16px">Target known</div><div id="knownList" class="known-list"></div></div></div><div id="contextColumn"><section id="checkpointConfiguration" class="card" aria-label="Checkpoint configuration"><div class="label">Checkpoint configuration</div><dl class="configuration-values"><dt>Training maps</dt><dd id="configurationMaps">Unknown</dd><dt>Agents during training</dt><dd id="configurationTrainingAgents">Unknown</dd><dt>Agents in this evaluation</dt><dd id="configurationEvaluationAgents">Unknown</dd></dl><p class="configuration-note meta">Training settings describe the checkpoint’s run, excluding earlier curriculum stages.</p></section><div id="buildingVisibilityCard" class="card"><div class="label">Building visibility</div><div id="storeyVisibility"></div><hr><label class="layer-control"><span><input id="showOuterWalls" type="checkbox"> Render outer walls</span></label><label class="layer-control"><span><input id="showRoof" type="checkbox"> Render roof</span></label><hr><label class="layer-control"><span><input id="showCellGrid" type="checkbox" checked> Cell grid</span></label><label class="layer-control" style="margin-top:16px"><span>Building transparency</span><span id="wallTransparencyValue" class="opacity-value">0%</span></label><input id="wallTransparency" type="range" min="0" max="100" step="1" value="0" aria-label="Building transparency"><p id="buildingSource" class="meta"></p><label id="roadmapOrangeControl" class="layer-control hidden" style="margin-top:18px"><span><input id="roadmapOrangeGeometry" type="checkbox"> Orange obstacle rendering</span></label></div></div></aside><main id="mainView" class="plots-hidden"><div id="scene"></div><section id="rewardPlots" class="hidden" aria-label="Reward progress"><div class="reward-plots-head"><span>REWARD PROGRESS</span><div id="rewardPlotLegend"></div></div><div id="absoluteRewardPlot" class="reward-chart"></div><div id="relativeRewardPlot" class="reward-chart"></div></section></main><aside class="panel">
<div id="heatmapControls" class="card hidden"><div class="label">Heatmap statistics</div><div class="stat-row"><span><i class="dot" style="background:var(--heat-chain)"></i>Chain success</span><b><span id="heatmapStatChain">—</span><span></span></b></div><div class="stat-row"><span><i class="dot" style="background:var(--heat-delivered)"></i>Found and delivered</span><b><span id="heatmapStatDelivered">—</span><span id="heatmapStatDeliveredDelta"></span></b></div><div class="stat-row"><span><i class="dot" style="background:var(--heat-visual)"></i>Visually found</span><b><span id="heatmapStatVisual">—</span><span id="heatmapStatVisualDelta"></span></b></div><div class="stat-row"><span><i class="dot" style="background:var(--heat-missed)"></i>Not found</span><b><span id="heatmapStatNotFound">—</span><span></span></b></div><hr class="heatmap-divider"><div class="label">Heatmap categories</div><label class="heatmap-category"><input id="heatmapShowChainSuccess" type="checkbox" checked><i class="dot" style="background:var(--heat-chain)"></i>Chain success</label><label class="heatmap-category"><input id="heatmapShowFoundDelivered" type="checkbox" checked><i class="dot" style="background:var(--heat-delivered)"></i>Found and delivered</label><label class="heatmap-category"><input id="heatmapShowVisuallyFound" type="checkbox" checked><i class="dot" style="background:var(--heat-visual)"></i>Visually found</label><label class="heatmap-category"><input id="heatmapShowNotFound" type="checkbox" checked><i class="dot" style="background:var(--heat-missed)"></i>Not found</label><div class="label" style="margin-top:16px">Required agreement</div><div id="heatmapAgreementButtons" class="agreement-buttons"></div></div>
<div id="playbackCard" class="card"><div class="label">Playback</div><div class="controls"><button id="play">▶ Play</button></div><div class="row"><span>Frame</span><b id="frame">0</b></div><div class="row"><span>Time</span><b id="time">0.0 s</b></div><select id="speed"><option value="0.25">0.25×</option><option value="0.5">0.5×</option><option selected value="1">1×</option><option value="2">2×</option><option value="4">4×</option></select><label style="display:block;margin-top:10px"><input id="loopReplay" type="checkbox"> Loop episode</label><label style="display:block;margin-top:10px"><input id="showRewardPlots" type="checkbox"> Reward debug plots</label></div>
<section id="replayAppearanceCard" class="card" aria-labelledby="replayAppearanceTitle">
<div id="replayAppearanceTitle" class="label">Replay appearance</div>
<label for="droneStyle">Drone style</label>
<select id="droneStyle"><option value="modern">Detailed 3D drone</option><option value="silhouette">Bold silhouette</option><option value="simple" selected>Simple markers</option></select>
<label style="display:block;margin-bottom:8px"><input id="showDroneLabels" type="checkbox"> Show drone labels</label>
<label for="landmarkStyle">Base and target style</label>
<select id="landmarkStyle"><option value="modern">Modern 3D models</option><option value="simple">Simple markers</option></select>
<label for="symbolMotion">Target and radio arcs</label>
<select id="symbolMotion"><option value="face">Face camera</option><option value="spin" selected>Spin upright</option></select>
<label class="layer-control" for="droneScale">Drone size <output id="droneScaleValue" for="droneScale">0.85×</output></label>
<input id="droneScale" type="range" min="0.25" max="4" step="0.05" value="0.85" disabled>
<label class="layer-control" for="baseScale">Base size <output id="baseScaleValue" for="baseScale">1.00×</output></label>
<input id="baseScale" type="range" min="0.25" max="4" step="0.05" value="1" disabled>
<label class="layer-control" for="targetScale">Target size <output id="targetScaleValue" for="targetScale">1.00×</output></label>
<input id="targetScale" type="range" min="0.25" max="4" step="0.05" value="1" disabled>
<button id="saveModelSizes" type="button" disabled>Save sizes as defaults</button>
<span id="modelSizeStatus" class="meta" role="status" aria-live="polite"></span>
<label class="layer-control" for="pieSize">Decommission indicator size <output id="pieSizeValue" for="pieSize">16 px</output></label>
<input id="pieSize" type="range" min="8" max="32" step="1" value="16">
<fieldset id="baseLinkColors">
<legend>Base-connected radio</legend>
<div class="base-color-options">
<label><input type="radio" name="baseLinkColor" value="#B395FA"><i class="line-key" style="color:#B395FA" aria-hidden="true"></i>Violet</label>
<label><input type="radio" name="baseLinkColor" value="#F2B84B"><i class="line-key" style="color:#F2B84B" aria-hidden="true"></i>Amber</label>
<label><input type="radio" name="baseLinkColor" value="#E991C7" checked><i class="line-key" style="color:#E991C7" aria-hidden="true"></i>Pink</label>
</div></fieldset>
<fieldset class="target-palettes"><legend>Target color</legend>
<div class="palette-options"><div>
<label><input id="targetPaletteGreen" type="radio" name="targetPalette"> Green</label>
<input id="targetGreen" aria-label="Green target tone" type="range" min="0" max="100" step="1" value="0">
<output id="targetGreenValue" for="targetGreen">#248B75</output></div><div>
<label><input id="targetPaletteWarm" type="radio" name="targetPalette" checked> Red-orange</label>
<input id="targetWarm" aria-label="Red-orange target tone" type="range" min="0" max="100" step="1" value="50">
<output id="targetWarmValue" for="targetWarm">#FB7185</output></div></div></fieldset>
</section>
<div id="replayPathCard" class="card"><div class="label">Reference roadmap path</div><label class="layer-control"><span><input id="showReplayPath" type="checkbox"> Show shortest path</span></label><label class="layer-control" style="margin-top:9px"><span><input id="showReplayPathNodes" type="checkbox" checked> Path waypoints</span></label><div id="replayPathLoading" class="loading hidden" role="status"><span class="spinner"></span><span>Computing path…</span></div><p id="replayPathStatus" class="meta" role="status" aria-live="polite" style="margin-bottom:0"></p></div><div id="cameraControls" class="card"><div class="label">Camera</div><label class="layer-control"><span>Elevation</span><span id="cameraElevationValue" class="opacity-value">10°</span></label><input id="cameraElevation" type="range" min="-85" max="85" step="1" value="10" aria-label="Camera elevation in degrees"><label class="layer-control" for="verticalPan"><span>Move building up / down</span><output id="verticalPanValue" for="verticalPan">0%</output></label><input id="verticalPan" type="range" min="-100" max="100" step="1" value="0" aria-label="Move building down or up in view"><label class="layer-control"><span><input id="autoRotate" type="checkbox"> Auto rotate</span><span id="rotateSpeedValue" class="opacity-value">10°/s</span></label><input id="rotateSpeed" type="range" min="-90" max="90" step="1" value="10" aria-label="Camera rotation speed in degrees per second"></div>
<div class="card"><div class="label">Layers</div><label class="layer-control"><span><input id="showCoverage" type="checkbox"> Coverage voxels</span><span id="coverageOpacityValue" class="opacity-value">2%</span></label><input id="coverageOpacity" class="opacity-control" type="range" min="0" max="1" step="0.001" value="0.02" aria-label="Coverage voxel opacity"><label class="layer-control"><span><input id="showVisualRange" type="checkbox"> Visual range</span><span id="visualOpacityValue" class="opacity-value">4.5%</span></label><input id="visualOpacity" class="opacity-control" type="range" min="0" max="1" step="0.001" value="0.045" aria-label="Visual range opacity"><label class="layer-control"><span><input id="showCommRange" type="checkbox"> Communication range</span><span id="commOpacityValue" class="opacity-value">2.5%</span></label><input id="commOpacity" class="opacity-control" type="range" min="0" max="1" step="0.001" value="0.025" aria-label="Communication range opacity"><label><input id="showLinks" type="checkbox" checked> Communication links</label><br><label><input id="showShell" type="checkbox" checked> Transparent shell</label><br>
<label><input id="showDecommissionSphere" type="checkbox"> Decommissioning sphere</label></div>
<div id="replayLegend" class="card legend"><div class="label">Legend</div>
<span><i class="dot" style="background:#60a5fa"></i>Uninformed drone / base</span>
<span><i class="dot" style="background:var(--replay-target-accent)"></i>Target and informed drone / base</span>
<span><i class="line-key" style="color:var(--replay-base-link)"></i>Base-connected radio</span>
<span><i class="line-key" style="color:var(--replay-target-accent)"></i>Target-connected radio</span>
<span><i class="line-key" style="color:#60a5fa"></i>Drone-to-drone radio</span>
<span><i class="line-key" style="color:var(--replay-target-accent)"></i>Visual contact</span>
<span><i class="line-key chain" style="color:var(--replay-chain)"></i>Selected chain</span></div>
<div id="selectedTarget" class="card hidden"><div class="label">Selected target</div><div id="selectedPoint" class="meta">Click a point to create a replay command.</div><input id="heatmapCommand" type="text" readonly style="margin-top:8px" value=""><button id="copyHeatmapCommand" type="button" style="margin-top:8px">Copy command</button></div>
</aside></div><script>
/* __REPLAY_MODELS__ */
const PUBLIC_INSPECTOR=typeof window==='undefined'?null:window.SWARMECHO_PUBLIC||null;
function checkpointApi(path,parameters={}){
    const query=new URLSearchParams(parameters);
    const checkpoint=new URLSearchParams(window.location.search).get('checkpoint');
    if(checkpoint!==null)query.set('checkpoint',checkpoint);
    return query.size?path+'?'+query:path;
}
let D,H,mode='replay',frame=0,playing=false,timer=null,playbackEpoch=0,playbackAnchorFrame=0,playbackAnchorTime=0,camera=null,heatmapAgreement=1,rotationFrame=null,rotationTime=null,cameraDragging=false,renderQueue=Promise.resolve();const $=id=>document.getElementById(id);const DEFAULT_CAMERA_ELEVATION=10*Math.PI/180,DEFAULT_CAMERA_DISTANCE=2.9*Math.pow(0.85,2),DEFAULT_CAMERA_PLANAR=DEFAULT_CAMERA_DISTANCE*Math.cos(DEFAULT_CAMERA_ELEVATION)/Math.SQRT2;const DEFAULT_CAMERA={eye:{x:DEFAULT_CAMERA_PLANAR,y:DEFAULT_CAMERA_PLANAR,z:DEFAULT_CAMERA_DISTANCE*Math.sin(DEFAULT_CAMERA_ELEVATION)},center:{x:0,y:0,z:0},up:{x:0,y:0,z:1},projection:{type:'perspective'}};let loadedArtifactId=null,cameraRevision=0;
function worldSize(){return D?.manifest?.world_size_m||H?.manifest?.world_size_m||[20,20,20]}
function renderConfiguration(data){
    const config=data.configuration||{},maps=config.training_maps||{},count=Number.isInteger(maps.count)&&maps.count>0?maps.count:null;
    const label=maps.kind==='random'?'randomly generated':maps.kind==='static'?'static':null;
    $('configurationMaps').textContent=label?(count?count.toLocaleString()+' '+label+' map'+(count===1?'':'s'):label+' maps · count unknown'):'Unknown';
    $('configurationTrainingAgents').textContent=config.training_agents||'Unknown';
    $('configurationEvaluationAgents').textContent=config.evaluation_agents||data.manifest?.agents||data.manifest?.num_agents||data.position?.[0]?.length||'Unknown';
}
const replayBoundsCache=new WeakMap();
function sceneAxes(replay){
    if(replay&&!replayBoundsCache.has(replay))replayBoundsCache.set(replay,replaySceneBounds(replay,worldSize()));
    const bounds=replay&&replayBoundsCache.get(replay);
    const axis=(title,k)=>({title,gridcolor:'#22304a',...(bounds?{autorange:false,range:[...bounds.ranges[k]]}:{})});
    return {xaxis:axis('X',0),yaxis:axis('Y',1),zaxis:axis('Z',2),
        ...(bounds?{aspectmode:'manual',aspectratio:{...bounds.aspectratio}}:{aspectmode:'data'})};
}
// Start without Plotly's turntable transition; configureUprightCamera installs
// the upright controller without restarting that transition on replay redraws.
function sceneLayout(revision){return {bgcolor:'#090e18',uirevision:revision+':'+cameraRevision,dragmode:'orbit',...sceneAxes(revision==='replay-camera'?D:null),camera:structuredClone(camera||DEFAULT_CAMERA)}}
const scenePlotConfig={responsive:true,displaylogo:false,modeBarButtonsToRemove:['toImage'],modeBarButtonsToAdd:[
  {name:'Download plot as a PNG',icon:Plotly.Icons.camera,click:downloadScenePng}
]};
function renderPlot(traces,revision,extra={}){const {sceneAnnotations=[],annotationOccluders={mins:[],maxs:[]},...layoutExtra}=extra;renderQueue=renderQueue.catch(()=>{}).then(()=>{if(camera)rememberCamera();$('scene').__droneAnnotationOccluders=annotationOccluders;return Plotly.react('scene',traces,{margin:{l:0,r:0,t:0,b:0},paper_bgcolor:'#090e18',scene:{...sceneLayout(revision),annotations:sceneAnnotations},...layoutExtra},scenePlotConfig).then(captureCamera)});return renderQueue}
function setLoading(active,message){$('loading').classList.toggle('hidden',!active);$('replayDiscovery').classList.toggle('hidden',active);if(active)$('loadingText').textContent=message}
function resizeMainView(){requestAnimationFrame(()=>{if(!$('scene').classList.contains('hidden')&&$('scene')._fullLayout)Plotly.Plots.resize($('scene'));for(const id of ['validationTrend','validationHistogram'])if($(id)?._fullLayout)Plotly.Plots.resize($(id));if(!$('rewardPlots').classList.contains('hidden'))for(const id of ['absoluteRewardPlot','relativeRewardPlot'])if($(id)._fullLayout)Plotly.Plots.resize($(id))})}
function updateRewardPlotsVisibility(){const visible=mode==='replay'&&$('showRewardPlots').checked;$('rewardPlots').classList.toggle('hidden',!visible);$('mainView').classList.toggle('plots-hidden',!visible);resizeMainView()}
function setMode(nextMode){mode=nextMode;$('buildingPanel').classList.toggle('no-episode',mode!=='replay');$('checkpointConfiguration').classList.toggle('hidden',mode==='roadmap');$('buildingPanel').style.visibility='visible';$('roadmapOrangeControl').classList.toggle('hidden',mode!=='roadmap');stopPlayback();$('frameNavigation').classList.toggle('hidden',mode!=='replay');for(const id of ['playbackCard','episodeCard','replayPathCard','replayAppearanceCard'])$(id).classList.toggle('hidden',mode!=='replay');$('showCoverage').closest('.card').classList.toggle('hidden',mode!=='replay');$('replayLegend').classList.toggle('hidden',mode!=='replay');$('heatmapControls').classList.toggle('hidden',mode!=='heatmap');$('selectedTarget').classList.toggle('hidden',mode!=='heatmap');if($('roadmapControls'))$('roadmapControls').classList.toggle('hidden',mode!=='roadmap');if(mode!=='replay'&&keyboardTrack==='frames')setNavigationTrack('maps');updateRewardPlotsVisibility();if(mode==='heatmap'){$('selectedPoint').textContent='Click a point to create a replay command.';$('heatmapCommand').value='';renderHeatmapAgreementButtons();updateHeatmapStats()}}
let replayPath=null,replayPathRequest=0;
function resetReplayPath(){replayPathRequest++;replayPath=null;$('showReplayPath').checked=false;$('replayPathLoading').classList.add('hidden');$('replayPathStatus').textContent=''}
async function requestReplayPath(){
    const request=++replayPathRequest,id=$('replaySelect').value;
    $('replayPathLoading').classList.remove('hidden');$('replayPathStatus').textContent='';
    try{
        while(request===replayPathRequest&&$('showReplayPath').checked){
            const response=await fetch(PUBLIC_INSPECTOR?'./reference-path.json':checkpointApi('/api/replay-path',{id}),{cache:PUBLIC_INSPECTOR?'default':'no-store'});
            if(!response.ok)throw Error('Path request failed');
            const result=await response.json();
            if(request!==replayPathRequest||!$('showReplayPath').checked)return;
            if(result.status==='ready'){
                replayPath=result.route;$('replayPathLoading').classList.add('hidden');
                $('replayPathStatus').textContent=result.route.physical_length_m.toFixed(2)+' m · '+result.route.waypoint_count+' waypoints'+(result.route.settings_source==='recorded'?'':' · default planner settings')+(result.route.geometry_source==='replay snapshot'?'':' · current map')+(result.route.layout==='fixed'?'':' · first-frame layout');
                draw(frame);return;
            }
            if(result.status==='error')throw Error(result.message);
            await new Promise(resolve=>setTimeout(resolve,700));
        }
    }catch(error){if(request===replayPathRequest){$('showReplayPath').checked=false;$('replayPathStatus').textContent=error.message}}
    if(request===replayPathRequest)$('replayPathLoading').classList.add('hidden');
}
$('showReplayPath').onchange=()=>{if($('showReplayPath').checked){if(replayPath)draw(frame);else requestReplayPath()}else{replayPathRequest++;$('replayPathLoading').classList.add('hidden');draw(frame)}};
$('showReplayPathNodes').onchange=()=>{if(mode==='replay'&&$('showReplayPath').checked&&replayPath)draw(frame)};
async function loadArtifactData(id){
    const response=await fetch(PUBLIC_INSPECTOR?'./data.json':checkpointApi('/api/replay',{id}),{cache:PUBLIC_INSPECTOR?'default':'no-store'});
    if(!response.ok)throw Error('Artifact failed to load');
    const data=await response.json();
    if(!PUBLIC_INSPECTOR||data.format!=='swarmecho-public-data/v1')return data;
    if(typeof DecompressionStream==='undefined')throw Error('Please use a current browser to open this compressed export.');
    const parts=[];for(const name of data.chunks){const chunk=await fetch('./'+name);if(!chunk.ok)throw Error('Export data chunk failed to load');parts.push(await chunk.arrayBuffer())}
    return new Response(new Blob(parts).stream().pipeThrough(new DecompressionStream('gzip'))).json();
}
function loadReplay(id,keepCamera=false){resetReplayPath();setLoading(true,'Loading artifact...');return loadArtifactData(id).then(d=>{clearValidationView();renderConfiguration(d);if(d.kind==='validation'){loadedArtifactId=String(id);return drawValidation(d)}if(!keepCamera){camera=null;cameraRevision++}loadedArtifactId=String(id);if(d.kind==='roadmap'){D=d;H=null;rewardPlotData=null;setupBuildingVisibility(keepCamera);$('roadmapOrangeGeometry').checked=false;setMode('roadmap');$('replayName').textContent=(d.manifest.map_name||'Roadmap')+' · '+d.layouts.length+' layouts';return drawRoadmap()}if(d.kind==='heatmap'){H=d;D=null;rewardPlotData=null;setupBuildingVisibility(keepCamera);setMode('heatmap');$('replayName').textContent=d.positions.length+' targets';return drawHeatmap()}D=d;H=null;rewardPlotData=prepareRewardPlots(d);setupBuildingVisibility(keepCamera);setMode('replay');frame=0;$('timeline').max=d.manifest.frames-1;$('replayName').textContent=d.manifest.frames+' frames';renderKnownList(d.manifest.agents||d.position[0].length);renderRewardLegend();return draw(0)}).finally(()=>setLoading(false))}
let artifactItems=[],artifactBusy=false,keyboardTrack='types';
let artifactStars=new Set();try{artifactStars=new Set(JSON.parse(localStorage.getItem('swarmecho.inspector.stars')||'[]'))}catch{}
function artifactParts(label){const start=label.indexOf('_[');return {run:start<0?label:label.slice(0,start),detail:start<0?'Open artifact':label.slice(start+2).replace(/\]_\[/g,' · ').replace(/\]$/,'')}}
function clearValidationView(){
    for(const id of ['validationTrend','validationHistogram'])if($(id))Plotly.purge(id);
    $('validationStats')?.remove();$('scene').classList.remove('hidden');$('buildingVisibilityCard').classList.remove('hidden');
}
function drawValidation(data){
    D=null;H=null;rewardPlotData=null;setMode('validation');$('scene').classList.add('hidden');$('buildingVisibilityCard').classList.add('hidden');
    const metrics=data.metrics,rows=data.maps||[],panel=document.createElement('section');panel.id='validationStats';panel.style.cssText='height:100%;overflow:auto;padding:24px;box-sizing:border-box';
    const title=document.createElement('h2');title.textContent='Validation · '+metrics.episodes.toLocaleString()+' episodes';panel.appendChild(title);
    const summary=document.createElement('p');summary.textContent='Success '+(100*metrics.success_rate).toFixed(2)+'% · 95% interval '+(100*metrics.success_ci_low).toFixed(2)+'–'+(100*metrics.success_ci_high).toFixed(2)+'% · Maps '+metrics.maps_evaluated+'/'+metrics.maps_total+' · Stage budget '+data.stage;panel.appendChild(summary);
    const details=document.createElement('p');details.className='meta';details.textContent='Mean episode length '+metrics.mean_length.toFixed(1)+' · Mean terminal population '+metrics.mean_population.toFixed(2)+' · Map p10 '+(100*metrics.p10_map_success_rate).toFixed(1)+'%. Per-map estimates use the sample counts shown below.';panel.appendChild(details);
    const trend=document.createElement('div');trend.id='validationTrend';panel.appendChild(trend);
    const histogram=document.createElement('div');histogram.id='validationHistogram';panel.appendChild(histogram);
    const search=document.createElement('input');search.placeholder='Search validation map ID';search.setAttribute('aria-label','Search validation maps');panel.appendChild(search);
    const sort=document.createElement('select');sort.setAttribute('aria-label','Sort validation maps');
    for(const [value,label] of [['worst','Lowest success first'],['best','Highest success first'],['samples','Fewest samples first'],['id','Map ID']]){const option=document.createElement('option');option.value=value;option.textContent=label;sort.appendChild(option)}panel.appendChild(sort);
    const table=document.createElement('table');table.style.cssText='width:100%;margin-top:18px;text-align:left;border-collapse:collapse';const head=document.createElement('thead'),header=document.createElement('tr');
    for(const label of ['Map','Episodes','Successes','Success','Mean length','Mean population']){const cell=document.createElement('th');cell.textContent=label;cell.style.padding='8px';header.appendChild(cell)}head.appendChild(header);table.appendChild(head);const body=document.createElement('tbody');table.appendChild(body);panel.appendChild(table);
    function renderRows(){
        const filtered=rows.filter(row=>row.map_id.toLowerCase().includes(search.value.toLowerCase()));
        filtered.sort((a,b)=>sort.value==='id'?a.map_id.localeCompare(b.map_id):sort.value==='samples'?a.episodes-b.episodes:((a.success_rate==null?Infinity:(sort.value==='best'?-a.success_rate:a.success_rate))-(b.success_rate==null?Infinity:(sort.value==='best'?-b.success_rate:b.success_rate))));
        body.replaceChildren();for(const row of filtered){const line=document.createElement('tr');for(const value of [row.map_id,row.episodes,row.successes,row.success_rate==null?'—':(100*row.success_rate).toFixed(1)+'%',row.mean_length==null?'—':row.mean_length.toFixed(1),row.mean_population==null?'—':row.mean_population.toFixed(2)]){const cell=document.createElement('td');cell.textContent=value;cell.style.cssText='padding:8px;border-bottom:1px solid var(--line)';line.appendChild(cell)}body.appendChild(line)}
    }
    search.oninput=renderRows;sort.onchange=renderRows;renderRows();
    if(!rows.length){const note=document.createElement('p');note.textContent='Per-map statistics were not saved for this pass.';panel.appendChild(note);search.disabled=true;sort.disabled=true}
    $('mainView').appendChild(panel);$('replayName').textContent='Validation · '+data.global_step.toLocaleString()+' training steps';
    const layout={height:240,paper_bgcolor:'transparent',plot_bgcolor:'transparent',font:{color:'#dce6f4'},margin:{t:35,b:45,l:55,r:15},yaxis:{tickformat:'.0%',range:[0,1]}};
    const history=data.history||[];
    Plotly.newPlot(trend,[{x:history.map(row=>row.global_step),y:history.map(row=>row.metrics.success_rate),mode:'lines+markers',name:'Validation success'}],{...layout,title:{text:'Validation success over training steps'},xaxis:{title:{text:'Training steps'}}},{responsive:true,displayModeBar:false});
    Plotly.newPlot(histogram,[{x:rows.filter(row=>row.success_rate!=null).map(row=>row.success_rate),type:'histogram',xbins:{start:0,end:1,size:.05}}],{...layout,title:{text:'Observed map success distribution'},xaxis:{tickformat:'.0%',range:[0,1]},yaxis:{title:{text:'Maps'}}},{responsive:true,displayModeBar:false});
}
function artifactKind(item){return item.kind||(/Heatmap/i.test(item.label)?'heatmap':'replay')}
function artifactSteps(item){const match=artifactParts(item.label).detail.match(/^(\d+(?:\.\d+)?)\s*([MkG])?(?:\s|$)/i);return match?Number(match[1])*({m:1e6,k:1e3,g:1e9}[(match[2]||'').toLowerCase()]||1):null}
function currentArtifact(){return artifactItems.find(item=>String(item.id)===$('replaySelect').value)}
const mapOrder=new Intl.Collator('en',{numeric:true});
const navigationTracks={types:'categoryNavigation',maps:'mapNavigation',frames:'frameNavigation'};
let checkpointPicker=null,matrixKind,matrixSelected=null;
const matrixButtons=new Map();

function artifactMap(item){
    return item.map_suite_map_id||item.random_eval_map_id||item.map_name||item.source_map_name||'Unrecorded map';
}
function buildCheckpointPicker(items){
    const maps=[...new Set(items.map(artifactMap))].sort(mapOrder.compare);
    const columns=new Map(maps.map((name,index)=>[name,index]));
    const kinds={heatmap:[],replay:[]},options=new Map();
    const rowByKind={heatmap:new Map(),replay:new Map()};
    const targetCounts=maps.map(()=>0);
    const oldestFirst=[...items].sort((a,b)=>(a.modified||0)-(b.modified||0)||String(a.id).localeCompare(String(b.id)));
    for(const item of oldestFirst){
        const kind=artifactKind(item),column=columns.get(artifactMap(item));
        const recordedCount=Number(item.required_agents);
        const agent=Number.isInteger(recordedCount)&&recordedCount>0?recordedCount:
            Number(/^required_agents_(\d+)$/.exec(item.target_selection||'')?.[1]);
        const label=kind==='heatmap'?'Heatmap':agent>0?'Agent_'+agent:'Target_'+(++targetCounts[column]);
        let row=rowByKind[kind].get(label);
        if(!row){
            row={label,requiredAgents:kind==='replay'&&agent>0?agent:null,cells:maps.map(()=>[])};
            rowByKind[kind].set(label,row);
        }
        row.cells[column].push({item,row,column});
    }
    for(const kind of ['heatmap','replay']){
        kinds[kind]=[...rowByKind[kind].values()].sort((a,b)=>mapOrder.compare(a.label,b.label));
        for(const row of kinds[kind]){
            for(const cell of row.cells){
                cell.reverse().forEach((option,index)=>{
                    const base='Map_'+(option.column+1)+': '+row.label;
                    option.label=index===0?base:base+' · #'+(index+1);
                    option.buttonLabel=index===0?base:'#'+(index+1);
                    options.set(String(option.item.id),option);
                });
            }
        }
    }
    return {maps,kinds,options};
}
function categoryTarget(item,kind){
    const selection=item&&checkpointPicker?.options.get(String(item.id));
    if(!selection)return null;
    const rows=checkpointPicker.kinds[kind];
    return (rows.find(row=>row.cells[selection.column].length)?.cells[selection.column][0]||
        rows[0]?.cells.find(cell=>cell.length)?.[0])?.item;
}
function setNavigationTrack(track){
    keyboardTrack=PUBLIC_INSPECTOR?'frames':$(navigationTracks[track]).classList.contains('hidden')?'types':track;
    for(const [name,id] of Object.entries(navigationTracks))$(id).dataset.active=String(keyboardTrack===name);
}
function renderArtifactMatrix(kind){
    if(kind===matrixKind)return;
    matrixKind=kind;
    matrixSelected=null;
    matrixButtons.clear();
    const container=$('mapChoices');
    container.replaceChildren();
    if(!kind)return;

    const groups=[[],[],[]];
    for(const row of checkpointPicker.kinds[kind]){
        // Target rows without an agent count follow the first block's agent rows.
        const group=row.requiredAgents>=7?2:row.requiredAgents>=4?1:0;
        groups[group].push(row);
    }
    for(const rows of groups){
        if(!rows.length)continue;
        const table=document.createElement('table');
        table.className='map-matrix';table.setAttribute('aria-label',rows.map(row=>row.label).join(', '));
        renderMapTable(table,rows);
        container.appendChild(table);
    }
}
function renderMapTable(table,rows){
    const header=table.createTHead().insertRow();
    const corner=document.createElement('th');header.appendChild(corner);
    checkpointPicker.maps.forEach((name,index)=>{
        const heading=document.createElement('th');
        heading.scope='col';heading.textContent='Map_'+(index+1);heading.title=name;
        header.appendChild(heading);
    });
    const body=table.createTBody();
    for(const row of rows){
        const tr=body.insertRow(),heading=document.createElement('th');
        heading.scope='row';heading.textContent=row.label;tr.appendChild(heading);
        for(const options of row.cells){
            const cell=tr.insertCell();
            if(!options.length){
                const missing=document.createElement('span');
                missing.className='map-choice-missing';missing.textContent='—';missing.setAttribute('aria-label','No evaluation');
                cell.appendChild(missing);
                continue;
            }
            const choices=document.createElement('div');choices.className='map-choice-list';cell.appendChild(choices);
            for(const option of options){
                const {item,label,buttonLabel}=option;
                const wrapper=document.createElement('div');wrapper.className='map-choice';
                const button=document.createElement('button');button.type='button';
                button.dataset.artifactId=item.id;
                if(buttonLabel===label){
                    const prefix=document.createElement('span');
                    prefix.className='map-matrix-prefix';prefix.textContent='Map_'+(option.column+1)+': ';
                    button.append(prefix,row.label);
                }else{button.textContent=buttonLabel}
                button.title=label+' · '+item.label;button.setAttribute('aria-label',label);
                button.onclick=()=>chooseArtifact(item,true);
                const star=artifactStarButton(item,label);star.dataset.artifactId=item.id;
                wrapper.append(button,star);choices.appendChild(wrapper);
                matrixButtons.set(String(item.id),{wrapper,button,star,option});
            }
        }
    }
}
function updateArtifactNavigation(){
    const item=currentArtifact(),id=item?String(item.id):null;
    for(const kind of ['heatmap','replay']){const button=$(kind+'Mode');button.setAttribute('aria-pressed',String(!!item&&artifactKind(item)===kind));button.disabled=artifactBusy||!item||!categoryTarget(item,kind)}
    $('previousCategory').disabled=artifactBusy||!item||artifactKind(item)!=='replay'||!categoryTarget(item,'heatmap');
    $('nextCategory').disabled=artifactBusy||!item||artifactKind(item)!=='heatmap'||!categoryTarget(item,'replay');
    $('mapNavigation').classList.toggle('hidden',!item);
    renderArtifactMatrix(item?artifactKind(item):null);
    setNavigationTrack(keyboardTrack);
    for(const [optionId,{wrapper,button,star,option}] of matrixButtons){
        const selected=optionId===id;
        wrapper.classList.toggle('selected',selected);
        button.setAttribute('aria-pressed',String(selected));
        button.disabled=star.disabled=artifactBusy;
        updateArtifactStarButton(star,option.item,option.label);
        if(selected&&matrixSelected!==id)wrapper.scrollIntoView({block:'nearest',inline:'nearest'});
    }
    matrixSelected=id;
    $('refreshReplays').disabled=artifactBusy;
    $('exportPublic').disabled=artifactBusy||!item;
    const summary=$('artifactPickerButton');
    const selection=id&&checkpointPicker?.options.get(id);
    summary.textContent=selection?(artifactStars.has(id)?'★ ':'')+selection.label:'No evaluations found';
    summary.title=item?.label||'';
    resizeMainView();
}
async function chooseArtifact(item,keepCamera=false){
    if(artifactBusy)return;
    const previous=currentArtifact(),matrix=$('mapNavigation');
    const restoreFocus=matrix.contains(document.activeElement);
    $('replaySelect').value=item.id;$('artifactPicker').open=false;artifactBusy=true;updateArtifactNavigation();
    try{await loadReplay(item.id,keepCamera)}
    catch(error){if(previous)$('replaySelect').value=previous.id;$('replayDiscovery').textContent=error.message}
    finally{
        artifactBusy=false;renderReplayList(artifactItems,$('replaySelect').value);
        if(restoreFocus&&(document.activeElement===document.body||matrix.contains(document.activeElement))){
            matrixButtons.get($('replaySelect').value)?.button.focus({preventScroll:true});
        }
    }
}
function moveCategory(direction){const item=currentArtifact();if(!item||artifactBusy)return;const kind=artifactKind(item),nextKind=direction<0&&kind==='replay'?'heatmap':direction>0&&kind==='heatmap'?'replay':null;if(nextKind){const next=categoryTarget(item,nextKind);if(next)chooseArtifact(next,true)}}
function moveMatrix(rowDirection,columnDirection,focusedId){
    if(artifactBusy||!checkpointPicker)return;
    const selection=checkpointPicker.options.get(focusedId||$('replaySelect').value);
    if(!selection)return;
    const rows=checkpointPicker.kinds[artifactKind(selection.item)];
    let row=rows.indexOf(selection.row)+rowDirection,column=selection.column+columnDirection;
    while(rows[row]?.cells[column]){
        const next=rows[row].cells[column][0];
        if(next){chooseArtifact(next.item,true);return}
        row+=rowDirection;column+=columnDirection;
    }
}
function starArtifact(item){
    if(artifactStars.has(item.id))artifactStars.delete(item.id);else artifactStars.add(item.id);
    try{localStorage.setItem('swarmecho.inspector.stars',JSON.stringify([...artifactStars]))}
    catch{$('replayDiscovery').textContent='Stars saved for this session only'}
    renderArtifactDropdown();
    updateArtifactNavigation();
}
function updateArtifactStarButton(star,item,label){const starred=artifactStars.has(item.id);star.className='artifact-star'+(starred?' starred':'');star.textContent=starred?'★':'☆';star.title=starred?'Unstar item':'Star item';star.setAttribute('aria-label',star.title+': '+label);star.setAttribute('aria-pressed',String(starred));star.onclick=()=>starArtifact(item)}
function artifactStarButton(item,label){const star=document.createElement('button');star.type='button';updateArtifactStarButton(star,item,label);return star}
function renderArtifactDropdown(){
    const panel=$('artifactSubmenu'),selected=$('replaySelect').value;
    const active=document.activeElement,focusedId=panel.contains(active)?active.dataset.artifactId:null;
    panel.replaceChildren();
    if(!artifactItems.length){panel.textContent='No evaluations found';return}

    const columns=document.createElement('div');columns.className='artifact-columns';panel.appendChild(columns);
    for(const [kind,title] of [['heatmap','Heatmaps'],['replay','Replays']]){
        const column=document.createElement('div'),heading=document.createElement('div');
        heading.className='label artifact-column-title';heading.textContent=title;column.appendChild(heading);
        columns.appendChild(column);
        checkpointPicker.maps.forEach((_,mapIndex)=>{
            for(const row of checkpointPicker.kinds[kind]){
                for(const {item,label} of row.cells[mapIndex]){
                    const cell=document.createElement('div');cell.className='artifact-cell';
                    const button=document.createElement('button');button.type='button';button.className='artifact-entry';
                    button.textContent=label;button.title=item.label;
                    button.classList.toggle('selected',String(item.id)===selected);
                    button.onclick=()=>chooseArtifact(item);
                    const star=artifactStarButton(item,label);star.dataset.artifactId=item.id;
                    cell.append(button,star);column.appendChild(cell);
                    if(String(item.id)===focusedId)star.focus({preventScroll:true});
                }
            }
        });
    }
}
function renderReplayList(items,preferredId){
    const select=$('replaySelect');
    if(items!==artifactItems){
        artifactItems=items;checkpointPicker=buildCheckpointPicker(items);
        matrixKind=undefined;
        select.replaceChildren(...items.map(item=>new Option(checkpointPicker.options.get(String(item.id)).label,item.id)));
    }
    const choice=items.find(item=>String(item.id)===String(preferredId))||items.find(item=>item.selected)||items[0];
    if(choice)select.value=choice.id;
    renderArtifactDropdown();
    updateArtifactNavigation();
}
document.addEventListener('click',event=>{if(!event.composedPath().includes($('artifactPicker')))$('artifactPicker').open=false});
document.addEventListener('keydown',event=>{
    if(event.key==='Escape'&&$('artifactPicker').open){$('artifactPicker').open=false;$('artifactPickerButton').focus()}
    if(event.defaultPrevented||event.altKey||event.ctrlKey||event.metaKey||event.shiftKey||
        event.target.closest('input,select,textarea,[contenteditable="true"]')||$('artifactPicker').open)return;
    const vertical=event.key==='ArrowUp'?-1:event.key==='ArrowDown'?1:0;
    const horizontal=event.key==='ArrowLeft'?-1:event.key==='ArrowRight'?1:0;
    if(!vertical&&!horizontal)return;
    event.preventDefault();
    const focusedChoice=event.target.closest('#mapNavigation button[data-artifact-id]');
    if(focusedChoice){moveMatrix(vertical,horizontal,focusedChoice.dataset.artifactId);return}
    if(vertical){
        const tracks=Object.keys(navigationTracks).filter(track=>!$(navigationTracks[track]).classList.contains('hidden'));
        const index=Math.max(0,Math.min(tracks.length-1,tracks.indexOf(keyboardTrack)+vertical));
        setNavigationTrack(tracks[index]);
    }else if(keyboardTrack==='maps'){
        moveMatrix(0,horizontal);
    }else{
        (keyboardTrack==='frames'?moveFrame:moveCategory)(horizontal);
    }
});
async function refreshArtifacts(){
    if(PUBLIC_INSPECTOR||artifactBusy)return;
    const selected=currentArtifact();
    artifactBusy=true;updateArtifactNavigation();setLoading(true,'Finding checkpoint evaluations...');
    try{
        const response=await fetch(checkpointApi('/api/replays'),{cache:'no-store'});
        if(!response.ok)throw Error('Evaluation list failed to load');
        const items=await response.json();
        await renderReplayList(items,selected?.id);
        const choice=currentArtifact();
        // Keep the current scene and playback position while refreshing.
        if(choice&&(!(D||H)||choice.id!==selected?.id))await loadReplay(choice.id,!!selected);
        if(!choice){
            stopPlayback();resetReplayPath();D=null;H=null;loadedArtifactId=null;
            $('replayName').textContent='';
            Plotly.purge('scene');
        }
        $('replayDiscovery').textContent=items.length?items.length+' entries in this checkpoint':'No completed evaluations in this checkpoint';
    }catch(error){$('replayDiscovery').textContent=error.message}
    finally{artifactBusy=false;setLoading(false);updateArtifactNavigation()}
}
function loadSelectedReplay(){const item=currentArtifact();if(item)return chooseArtifact(item)}
let exportArtifactId=null,exportBaseArtifact=null,exportBusy=false,exportThumbnailData=null,exportThumbnailPromise=null,exportDialogGeneration=0;
const EXPORT_FIELDS=['exportSubmit','exportClose','exportSlug','exportArtifactName','exportOverwrite','exportReferencePath','exportSection','exportNewSection','exportTags','exportIncludeThumbnail'];
function urlName(value){return String(value).normalize('NFKD').replace(/[\u0300-\u036f]/g,'').toLowerCase().replace(/[^a-z0-9]+/g,'-').replace(/^-+|-+$/g,'')}
function updateExportName(){
    if(!exportBaseArtifact)return;
    const parts=artifactParts(exportBaseArtifact.label),steps=artifactSteps(exportBaseArtifact)!==null?urlName(parts.detail.split(' · ')[0]):'',suffix=urlName($('exportArtifactName').value).slice(0,40).replace(/-+$/,'');
    const tail=[steps,suffix].filter(Boolean),space=80-tail.reduce((length,value)=>length+value.length+1,0);
    const run=urlName(parts.run).slice(0,space).replace(/-+$/,'')||'artifact';
    $('exportSlug').value=[run,...tail].join('-');
}
$('exportArtifactName').oninput=updateExportName;
async function captureExportThumbnail(){
    await renderQueue;
    rememberCamera();
    const graph=$('scene'),pose=structuredClone(camera||DEFAULT_CAMERA),center=pose.center||{x:0,y:0,z:0},eye={x:pose.eye.x-center.x,y:pose.eye.y-center.y,z:pose.eye.z-center.z},size=worldSize(),mean=Math.cbrt(size[0]*size[1]*size[2])||1;
    // Fit a fresh offscreen scene, independent of the live camera's zoom/pan.
    // A conservative bounding-sphere distance leaves room for axis labels.
    const radius=Math.hypot(...size.map(value=>value/mean))/Math.sin(Math.PI/8),length=Math.hypot(eye.x,eye.y,eye.z)||1;
    pose.eye={x:eye.x/length*radius,y:eye.y/length*radius,z:eye.z/length*radius};pose.center={x:0,y:0,z:0};
    const preview=document.createElement('div');preview.style.cssText='position:fixed;left:-10000px;top:0;width:1280px;height:800px;pointer-events:none';document.body.appendChild(preview);
    try{
        const layout={width:1280,height:800,autosize:false,margin:{l:0,r:0,t:0,b:0},paper_bgcolor:'#090e18',showlegend:false,scene:{...structuredClone(graph.layout.scene),camera:pose}};
        await Plotly.newPlot(preview,structuredClone(graph.data),layout,{staticPlot:true,displayModeBar:false});
        const source=new Image();source.src=await Plotly.toImage(preview,{format:'png',width:1280,height:800});await source.decode();
        const scan=document.createElement('canvas');scan.width=1280;scan.height=800;const context=scan.getContext('2d',{willReadFrequently:true});context.drawImage(source,0,0);
        const pixels=context.getImageData(0,0,1280,800).data;let left=1280,top=800,right=-1,bottom=-1;
        for(let y=0;y<800;y++)for(let x=0;x<1280;x++){const index=(y*1280+x)*4;if(pixels[index+3]>0&&Math.abs(pixels[index]-9)+Math.abs(pixels[index+1]-14)+Math.abs(pixels[index+2]-24)>36){left=Math.min(left,x);right=Math.max(right,x);top=Math.min(top,y);bottom=Math.max(bottom,y)}}
        if(right<left)throw Error('Preview has no visible geometry');
        const width=right-left+1,height=bottom-top+1,scale=Math.min(608/width,368/height),output=document.createElement('canvas');output.width=640;output.height=400;
        const target=output.getContext('2d');target.fillStyle='#090e18';target.fillRect(0,0,640,400);target.drawImage(scan,left,top,width,height,(640-width*scale)/2,(400-height*scale)/2,width*scale,height*scale);
        return output.toDataURL('image/png');
    }finally{Plotly.purge(preview);preview.remove()}
}
$('exportSection').onchange=()=>{const create=$('exportSection').value==='';$('exportNewSectionOption').classList.toggle('hidden',!create);$('exportNewSection').required=create};
$('exportIncludeThumbnail').onchange=()=>{$('exportThumbnail').classList.toggle('hidden',!$('exportIncludeThumbnail').checked||!exportThumbnailData)};
$('exportPublic').onclick=async()=>{
    const item=currentArtifact();if(!item)return;const generation=++exportDialogGeneration;
    exportArtifactId=item.id;exportBaseArtifact=item;$('exportArtifactName').value='';updateExportName();$('exportOverwrite').checked=false;
    $('exportTags').value='';$('exportNewSection').value='';$('exportNewSection').required=false;$('exportNewSectionOption').classList.add('hidden');
    $('exportPathOption').classList.toggle('hidden',artifactKind(item)!=='replay');$('exportReferencePath').checked=artifactKind(item)==='replay';
    $('exportStatus').textContent='';$('exportPreview').classList.add('hidden');$('exportIncludeThumbnail').checked=true;exportThumbnailData=null;$('exportThumbnail').classList.add('hidden');
    $('exportSection').replaceChildren(new Option('General','General'),new Option('Create a new section…',''));
    $('exportDialog').showModal();$('exportThumbnailStatus').textContent='Preparing preview…';
    exportThumbnailPromise=(async()=>{try{const image=await captureExportThumbnail();if(generation!==exportDialogGeneration)return;exportThumbnailData=image;$('exportThumbnail').src=image;$('exportThumbnail').classList.toggle('hidden',!$('exportIncludeThumbnail').checked);$('exportThumbnailStatus').textContent='Fits the building to the image, preserving your viewing angle and visible layers.'}catch{if(generation===exportDialogGeneration){exportThumbnailData=null;$('exportThumbnailStatus').textContent='Preview unavailable. The page can still be exported.'}}})();
    try{const response=await fetch('/api/export-sections',{cache:'no-store'});if(!response.ok)throw Error();const sections=await response.json();if(generation!==exportDialogGeneration)return;const selected=$('exportSection').value;const options=[...new Set(['General',...sections])];$('exportSection').replaceChildren(...options.map(section=>new Option(section,section)),new Option('Create a new section…',''));$('exportSection').value=selected}catch{if(generation===exportDialogGeneration)$('exportStatus').textContent='Existing sections could not be loaded. You can still create a new section.'}
};
$('exportClose').onclick=()=>{if(!exportBusy)$('exportDialog').close()};
$('exportDialog').addEventListener('close',()=>{exportDialogGeneration++});
$('exportDialog').addEventListener('cancel',event=>{if(exportBusy)event.preventDefault()});
$('exportForm').onsubmit=async event=>{
    event.preventDefault();if(exportBusy)return;exportBusy=true;
    for(const id of EXPORT_FIELDS)$(id).disabled=true;
    $('exportStatus').textContent='Preparing export'+($('exportReferencePath').checked?' and reference path':'')+'…';
    try{
        if($('exportIncludeThumbnail').checked)await exportThumbnailPromise;
        const response=await fetch(checkpointApi('/api/export'),{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id:exportArtifactId,slug:$('exportSlug').value,title:$('exportSlug').value,reference_path:$('exportReferencePath').checked,overwrite:$('exportOverwrite').checked,section:$('exportSection').value===''?$('exportNewSection').value:$('exportSection').value,tags:$('exportTags').value.split(',').map(tag=>tag.trim()).filter(Boolean),thumbnail:$('exportIncludeThumbnail').checked?exportThumbnailData:null})});
        const job=await response.json();if(!response.ok)throw Error(job.message||'Export request failed');
        while(true){await new Promise(resolve=>setTimeout(resolve,1000));const poll=await fetch(checkpointApi('/api/export',{id:job.id}),{cache:'no-store'});if(!poll.ok)throw Error('Export status failed to load');const result=await poll.json();if(result.status==='error')throw Error(result.message);if(result.status==='ready'){$('exportStatus').textContent='Exported '+result.path+' ('+result.size_mib.toFixed(1)+' MiB).'+(result.warning?' '+result.warning:'')+' Commit and push public-inspector/ to publish.';$('exportPreview').href='/public-inspector/'+result.url_path;$('exportPreview').classList.remove('hidden');break}}
    }catch(error){$('exportStatus').textContent=error.message}
    finally{exportBusy=false;for(const id of EXPORT_FIELDS)$(id).disabled=false}
};
$('replaySelect').onchange=loadSelectedReplay;
$('refreshReplays').onclick=refreshArtifacts;
for(const [track,id] of Object.entries(navigationTracks))$(id).onfocusin=()=>setNavigationTrack(track);
$('previousCategory').onclick=()=>{setNavigationTrack('types');moveCategory(-1)};
$('nextCategory').onclick=()=>{setNavigationTrack('types');moveCategory(1)};
$('previousFrame').onclick=()=>{setNavigationTrack('frames');moveFrame(-1)};
$('nextFrame').onclick=()=>{setNavigationTrack('frames');moveFrame(1)};
for(const kind of ['heatmap','replay'])$(kind+'Mode').onclick=()=>{
    setNavigationTrack('types');
    const item=currentArtifact();
    if(item&&artifactKind(item)!==kind){const next=categoryTarget(item,kind);if(next)chooseArtifact(next,true)}
};
const baseLinkColors = $('baseLinkColors');
let replayBaseLinkColor = baseLinkColors.querySelector(':checked').value;
document.documentElement.style.setProperty('--replay-base-link',replayBaseLinkColor);
baseLinkColors.addEventListener('change',event=>{
    replayBaseLinkColor=event.target.value;
    document.documentElement.style.setProperty('--replay-base-link',replayBaseLinkColor);
    redrawReplayAppearance();
});
initializeReplayAppearance().then(refreshArtifacts);
function lineTrace(points,color,width=3){return {type:'scatter3d',mode:'lines',x:points.map(p=>p[0]),y:points.map(p=>p[1]),z:points.map(p=>p[2]),line:{color,width},hoverinfo:'skip'}}
function boxTrace(s){let [x,y,z]=s,p=[[0,0,0],[x,0,0],[x,y,0],[0,y,0],[0,0,0],[0,0,z],[x,0,z],[x,y,z],[0,y,z],[0,0,z],[null,null,null],[x,0,0],[x,0,z],[null,null,null],[x,y,0],[x,y,z],[null,null,null],[0,y,0],[0,y,z]];return lineTrace(p,'rgba(120,155,205,.48)',2)}
const CUBE_FACES=[[0,1,2],[0,2,3],[4,6,5],[4,7,6],[0,4,5],[0,5,1],[1,5,6],[1,6,2],[2,6,7],[2,7,3],[3,7,4],[3,4,0]];
function coverageTrace(coverage,cellSize,opacity){let x=[],y=[],z=[],i=[],j=[],k=[];for(let a=0;a<coverage.length;a++)for(let b=0;b<coverage[a].length;b++)for(let c=0;c<coverage[a][b].length;c++)if(coverage[a][b][c]){let o=x.length,px=a*cellSize,py=b*cellSize,pz=c*cellSize;[[px,py,pz],[px+cellSize,py,pz],[px+cellSize,py+cellSize,pz],[px,py+cellSize,pz],[px,py,pz+cellSize],[px+cellSize,py,pz+cellSize],[px+cellSize,py+cellSize,pz+cellSize],[px,py+cellSize,pz+cellSize]].forEach(v=>{x.push(v[0]);y.push(v[1]);z.push(v[2])});CUBE_FACES.forEach(q=>{i.push(o+q[0]);j.push(o+q[1]);k.push(o+q[2])})}return x.length?{type:'mesh3d',x,y,z,i,j,k,color:'#38bdf8',opacity,flatshading:true,hoverinfo:'skip',lighting:{ambient:.8,diffuse:.25,specular:0}}:null}
function sphereTrace(centres,radius,color,opacity){let x=[],y=[],z=[],i=[],j=[],k=[],lon=12,lat=8;centres.forEach(centre=>{let o=x.length;for(let row=0;row<=lat;row++)for(let col=0;col<=lon;col++){let theta=Math.PI*row/lat,phi=2*Math.PI*col/lon;x.push(centre[0]+radius*Math.sin(theta)*Math.cos(phi));y.push(centre[1]+radius*Math.sin(theta)*Math.sin(phi));z.push(centre[2]+radius*Math.cos(theta))}for(let row=0;row<lat;row++)for(let col=0;col<lon;col++){let a=o+row*(lon+1)+col,b=a+lon+1;i.push(a,b,a+1);j.push(b,b+1,b);k.push(a+1,a+1,b+1)}});return {type:'mesh3d',x,y,z,i,j,k,color,opacity,flatshading:true,hoverinfo:'skip',lighting:{ambient:1,diffuse:0,specular:0}}}
const HEATMAP_COLORS={chain_success:'#4ade80',found_and_delivered:'#60a5fa',visually_found:'#fcd34d',not_found:'#fb7185'};
const HEATMAP_CATEGORY_CONTROLS={chain_success:'heatmapShowChainSuccess',found_and_delivered:'heatmapShowFoundDelivered',visually_found:'heatmapShowVisuallyFound',not_found:'heatmapShowNotFound'};
let heatmapAgreementData=null;
function renderHeatmapAgreementButtons(){let buttons=$('heatmapAgreementButtons');buttons.replaceChildren();let total=Number(H?.manifest?.robustness_runs)||1;if(heatmapAgreementData!==H){heatmapAgreementData=H;heatmapAgreement=total}for(let agreement=1;agreement<=total;agreement++){let button=document.createElement('button');button.type='button';button.textContent=agreement+'/'+total;button.classList.toggle('selected',agreement===heatmapAgreement);button.onclick=()=>{heatmapAgreement=agreement;renderHeatmapAgreementButtons();updateHeatmapStats();drawHeatmap()};buttons.appendChild(button)}}
function updateHeatmapStats(){let counts={chain_success:0,found_and_delivered:0,visually_found:0,not_found:0};H.positions.forEach((_,index)=>counts[heatmapStage(index)]++);let total=H.positions.length||1,chain=counts.chain_success/total,delivered=(counts.chain_success+counts.found_and_delivered)/total,visual=(counts.chain_success+counts.found_and_delivered+counts.visually_found)/total,percent=value=>Math.round(value*100)+'%',delta=value=>(value>=0?'+':'')+Math.round(value*100)+'%';$('heatmapStatChain').textContent=percent(chain);$('heatmapStatDelivered').textContent=percent(delivered);$('heatmapStatDeliveredDelta').textContent='('+delta(delivered-chain)+')';$('heatmapStatVisual').textContent=percent(visual);$('heatmapStatVisualDelta').textContent='('+delta(visual-chain)+')';$('heatmapStatNotFound').textContent=percent(counts.not_found/total)}
function quoteShellArg(value){return "'" + String(value).replaceAll("'", "'\\''") + "'"}
function showHeatmapCommand(index,stage){
  const formatXYZ = point => point.map(value => Number(value).toPrecision(9)).join(',');
  const coords = formatXYZ(H.positions[index]);
  const base = H.base_positions ? formatXYZ(H.base_positions[index]) : null;
  $('selectedPoint').textContent = stage+' · target ('+coords+')'+(base ? ' · base ('+base+')' : '');
  if(PUBLIC_INSPECTOR)return;
  const manifest=H.manifest;
  const checkpoint=quoteShellArg(manifest.checkpoint||'<checkpoint-path>');
  const mapId=manifest.map_suite_map_id||manifest.random_eval_map_id;
  const authoredMap=manifest.source_map_path;
  let mapArg='';
  if(authoredMap)mapArg=' eval_map='+quoteShellArg(authoredMap);
  else if(mapId)mapArg=' map_suite_map_id='+quoteShellArg(mapId);
  $('heatmapCommand').value='uv run swarmecho-evaluate checkpoint='+checkpoint+' mode=selective_manual_pick target_position='+coords+(base ? ' base_position='+base : '')+mapArg;
}
function heatmapStage(index){if(!H.stage_rates)return H.stages[index];let total=Number(H.manifest.robustness_runs)||1,confidence=Math.min(total,Math.max(1,heatmapAgreement))/total,epsilon=1e-9;if(H.stage_rates.chain_success[index]+epsilon>=confidence)return 'chain_success';if(H.stage_rates.found_and_delivered[index]+epsilon>=confidence)return 'found_and_delivered';if(H.stage_rates.visually_found[index]+epsilon>=confidence)return 'visually_found';return 'not_found'}
function drawHeatmap(){let traces=buildingTraces(),groups={chain_success:[],found_and_delivered:[],visually_found:[],not_found:[]};H.positions.forEach((point,index)=>{let stage=heatmapStage(index),rates=H.stage_rates?{chain:H.stage_rates.chain_success[index],delivered:H.stage_rates.found_and_delivered[index],visual:H.stage_rates.visually_found[index]}:{chain:Number(stage==='chain_success'),delivered:Number(stage==='chain_success'||stage==='found_and_delivered'),visual:Number(stage!=='not_found')};(groups[stage]||groups.not_found).push({point,index,stage,rates})});if(H.manifest.world_size_m)traces.push(boxTrace(H.manifest.world_size_m));if(H.obstacle_min?.length&&H.manifest.obstacle_layout_mode==='fixed')H.obstacle_min[0].forEach((lo,i)=>{traces.push(cuboidMesh(lo,H.obstacle_max[0][i]));traces.push(cuboidLines(lo,H.obstacle_max[0][i],'rgba(255,190,100,.8)'))});Object.entries(groups).forEach(([stage,entries])=>{if(!entries.length||!$(HEATMAP_CATEGORY_CONTROLS[stage]).checked)return;let points=entries.map(entry=>entry.point),color=HEATMAP_COLORS[stage];traces.push({type:'scatter3d',mode:'markers',x:points.map(point=>point[0]),y:points.map(point=>point[1]),z:points.map(point=>point[2]),customdata:entries.map(entry=>[entry.index,entry.stage,entry.rates.chain,entry.rates.delivered,entry.rates.visual,(H.final_chain_length||[])[entry.index]||0]),marker:{size:8,color,opacity:.55,line:{color:'#e5eefc',width:1}},hovertemplate:stage+'<br>x=%{x:.2f}<br>y=%{y:.2f}<br>z=%{z:.2f}<br>chain success=%{customdata[2]:.0%}<br>found and delivered=%{customdata[3]:.0%}<br>visually found=%{customdata[4]:.0%}<br>final chain length=%{customdata[5]:.2f}m<extra>Click to create replay command</extra>'})});return renderPlot(traces,'heatmap-camera',{uirevision:'heatmap-camera',showlegend:false})}
function cameraOffset(pose){
    return {x:pose.eye.x-pose.center.x,y:pose.eye.y-pose.center.y,z:pose.eye.z-pose.center.z};
}
function sceneHeight(){return $('scene')._fullLayout?.scene?.aspectratio?.z||1}
function updateElevation(){
    const pose=camera||DEFAULT_CAMERA,offset=cameraOffset(pose);
    const angle=Math.round(Math.atan2(offset.z,Math.hypot(offset.x,offset.y))*180/Math.PI);
    $('cameraElevation').value=angle;$('cameraElevationValue').textContent=angle+'°';
    const pan=Math.round(-100*pose.center.z/sceneHeight());
    $('verticalPan').value=pan;$('verticalPanValue').textContent=pan+'%';
}
function configureUprightCamera(){
    const live=$('scene')._fullLayout?.scene?._scene;
    if(!live?.camera?.view?.setMode)return;
    if(!live.__uprightControls){
        const updateFx=live.updateFx;
        live.updateFx=function(dragmode,hovermode){
            const view=this.camera.view;
            if(this.__uprightView!==view){
                // Horizontal wheel/touch rotation must not roll the building.
                const rotate=view.rotate;
                view.rotate=function(timestamp,horizontal,vertical){return rotate.call(this,timestamp,horizontal,vertical,0)};
                this.__uprightView=view;
            }
            if(dragmode==='orbit'||dragmode==='turntable'){
                // Calling camera.mode='turntable' starts a new 500 ms tween,
                // even when the mode is unchanged. Switch the controller directly.
                if(this.camera.view.getMode()!=='turntable'){
                    const pose=this.getCamera();
                    this.camera.view.setMode('turntable');
                    this.camera.lookAt([pose.eye.x,pose.eye.y,pose.eye.z],[pose.center.x,pose.center.y,pose.center.z],[0,0,1]);
                }
                this.camera.keyBindingMode='rotate';
                this.fullSceneLayout.hovermode=hovermode;
            }else updateFx.call(this,dragmode,hovermode);
        };
        live.__uprightControls=true;
    }
    live.updateFx(live.fullSceneLayout.dragmode,live.fullSceneLayout.hovermode);
}
function captureCamera(){installDroneAnnotationOcclusion($('scene')._fullLayout?.scene?._scene);configureUprightCamera();rememberCamera();updateElevation();let scene=$('scene');if(!scene.on)return;if(!scene.__cameraListener){const changed=event=>{if(Object.keys(event).some(key=>key.startsWith('scene.camera'))){configureUprightCamera();rememberCamera();updateElevation();scheduleReplaySymbolPose()}};scene.on('plotly_relayout',changed);scene.on('plotly_relayouting',changed);scene.addEventListener('pointerdown',event=>{if(event.target.tagName==='CANVAS'){cameraDragging=true;scheduleReplaySymbolPose()}});const released=()=>{cameraDragging=false};document.addEventListener('pointerup',released);document.addEventListener('pointercancel',released);window.addEventListener('blur',released);scene.__cameraListener=true}if(!scene.__heatmapClickListener){scene.on('plotly_click',event=>{if(mode!=='heatmap')return;let point=event.points.find(item=>item.customdata);if(point)showHeatmapCommand(point.customdata[0],point.customdata[1])});scene.__heatmapClickListener=true}updateAutoRotate();scheduleReplaySymbolPose()}
function rememberCamera(){const layout=$('scene')._fullLayout?.scene,live=layout?._scene;let current=live?.getCamera?live.getCamera():layout?.camera;if(current)camera=structuredClone(current)}
function applyCameraPose(next){
    camera={...structuredClone(next),up:{x:0,y:0,z:1}};
    const graph=$('scene'),layout=graph._fullLayout?.scene,live=layout?._scene;
    // Camera-only animation must not run Plotly's layout/data update pipeline.
    // Keep both layout copies in sync so replay redraws retain the live pose.
    if(live?.camera?.lookAt&&live?.glplot?.redraw){
        const {eye,center={x:0,y:0,z:0},up={x:0,y:0,z:1}}=camera;
        live.camera.lookAt([eye.x,eye.y,eye.z],[center.x,center.y,center.z],[up.x,up.y,up.z]);
        layout.camera=structuredClone(camera);
        if(graph.layout?.scene)graph.layout.scene.camera=structuredClone(camera);
        live.glplot.redraw();
        scheduleReplaySymbolPose();
    }else if(layout)return Plotly.relayout(graph,{'scene.camera':structuredClone(camera)});
}
function rotateCamera(timestamp){
    rotationFrame=null;
    if(!$('autoRotate').checked){rotationTime=null;return}
    const elapsed=rotationTime===null?0:Math.min((timestamp-rotationTime)/1000,.1);rotationTime=timestamp;
    // Mouse/touch orbit takes precedence while playback and its clock continue.
    const live=$('scene')._fullLayout?.scene?._scene;
    if(!cameraDragging&&!live?.camera?.mouseListener?.buttons&&elapsed){
        rememberCamera();
        const speed=+$('rotateSpeed').value*Math.PI/180,current=camera||DEFAULT_CAMERA,offset=cameraOffset(current),angle=speed*elapsed,cos=Math.cos(angle),sin=Math.sin(angle);
        if(angle)applyCameraPose({...current,eye:{x:current.center.x+offset.x*cos-offset.y*sin,y:current.center.y+offset.x*sin+offset.y*cos,z:current.eye.z}});
    }
    rotationFrame=requestAnimationFrame(rotateCamera);
}
function updateAutoRotate(){if($('autoRotate').checked&&!rotationFrame){rotationTime=null;rotationFrame=requestAnimationFrame(rotateCamera)}else if(!$('autoRotate').checked&&rotationFrame){cancelAnimationFrame(rotationFrame);rotationFrame=null;rotationTime=null}}
function distance3(a,b){return Math.hypot(...a.map((v,k)=>v-b[k]))}
function segmentBlocked(a,b,mins,maxs){return mins.some((lo,q)=>{let hi=maxs[q],near=0,far=1;for(let k=0;k<3;k++){let d=b[k]-a[k];if(Math.abs(d)<1e-9){if(a[k]<lo[k]||a[k]>hi[k])return false;continue}let x=(lo[k]-a[k])/d,y=(hi[k]-a[k])/d;near=Math.max(near,Math.min(x,y));far=Math.min(far,Math.max(x,y));if(far<near)return false}return far>=near&&far>1e-6&&near<1-1e-6})}
let roadmapUiData=null,roadmapLayoutIndex=null,roadmapPaths=[],roadmapPairMode=false;
function updateRoadmapRanges(){
    const comm=Number($('roadmapCommRange').value);
    $('roadmapRoutes').querySelectorAll('[data-distance]').forEach(cell=>{cell.textContent=Number.isFinite(comm)&&comm>0?'['+(Number(cell.dataset.distance)/comm).toFixed(2)+']':'[—]'});
}
function ensureRoadmapUi(){
    if(!$('roadmapControls')){const card=document.createElement('div');card.id='roadmapControls';card.className='card';card.innerHTML='<div class="label">Roadmap paths</div><label>Layout <select id="roadmapLayout"></select></label><div class="row" style="margin:14px 0"><span>Roadmap nodes</span><b id="roadmapNodeCount" style="font-size:24px">—</b></div><label><input id="showRoadmapEdges" type="checkbox"> Visibility edges</label><br><label><input id="showRoadmapNodes" type="checkbox" checked> Vertices / nodes</label><p class="meta">Ranked by length in metres (lower is better). Differences are relative to the shortest path, not episode rewards.</p><div id="roadmapRoutes"></div>';$('mainView').nextElementSibling.prepend(card);$('roadmapLayout').onchange=drawRoadmap;['showRoadmapEdges','showRoadmapNodes'].forEach(id=>$(id).onchange=drawRoadmap)}
    if(!$('roadmapCommRange')){const label=document.createElement('label');label.style.display='block';label.textContent='Communication range (m) ';const input=document.createElement('input');input.id='roadmapCommRange';input.type='number';input.min='0.01';input.step='any';input.value='50';input.style.width='80px';input.oninput=updateRoadmapRanges;label.appendChild(input);$('roadmapControls').insertBefore(label,$('roadmapControls').querySelector('p.meta'))}
    if(roadmapUiData!==D){roadmapUiData=D;roadmapLayoutIndex=null;$('roadmapLayout').replaceChildren();D.layouts.forEach((_,i)=>$('roadmapLayout').add(new Option('Layout '+(i+1),i)));$('roadmapLayout').value='0'}
    const index=+$('roadmapLayout').value||0;
    if(roadmapLayoutIndex!==index){
        roadmapLayoutIndex=index;const layout=D.layouts[index];$('roadmapNodeCount').textContent=layout.vertices.length.toLocaleString();roadmapPairMode=Array.isArray(layout.pairs);
        roadmapPaths=roadmapPairMode?layout.pairs.map((pair,i)=>{const path=pair.path,physical=path.slice(1).reduce((sum,p,j)=>sum+distance3(p,path[j]),0);return {path,physical,length:pair.path_length_m??physical,corners:pair.path_corner_count??null,base:pair.base,target:pair.target,rank:pair.rank??i+1}}):layout.paths.map((path,i)=>{const physical=path.slice(1).reduce((sum,p,j)=>sum+distance3(p,path[j]),0),length=layout.path_lengths_m?.[i]??physical,bonus=Number(D.manifest.roadmap_corner_bonus_m),corners=layout.path_corner_counts?.[i]??(bonus>0?Math.max(0,Math.round((length-physical)/bonus)):null);return {path,physical,length,corners}}).sort((a,b)=>a.length-b.length);
        $('roadmapControls').querySelector('p.meta').textContent=roadmapPairMode?'Longest farthest-point pairs, ranked by distance. Each checkbox shows one path and its B/T endpoints. '+(D.manifest.path_metric||'Distance in metres'):(D.manifest.path_metric||'Visibility-graph length (m); lower is better')+'. Differences use this score, including any configured corner allowance.';
        const panel=$('roadmapRoutes');panel.replaceChildren();
        if(!roadmapPaths.length)panel.textContent='No route found in this visibility graph.';
        roadmapPaths.forEach(({length,physical,corners},i)=>{const label=document.createElement('label'),input=document.createElement('input'),text=document.createElement('span');label.style.display='block';label.style.margin='10px 0';label.style.color='hsl('+(70+i*55)+' 85% 70%)';input.type='checkbox';input.id='showRoute'+i;input.checked=true;input.onchange=drawRoadmap;
            const best=roadmapPaths[0].length,delta=length-best; text.textContent=roadmapPairMode?' #'+roadmapPaths[i].rank+' · '+length.toFixed(2)+' m':' #'+(i+1)+(i?' · +'+delta.toFixed(2)+' m vs best':' · shortest');label.append(input,text);
            if(roadmapPairMode){const pair=roadmapPaths[i],where=document.createElement('span'),coords=p=>p.map(v=>Number(v).toFixed(1)).join(', ');where.style.cssText='display:block;margin:4px 0 0 20px;font-size:12px';where.textContent='B ('+coords(pair.base)+') → T ('+coords(pair.target)+')';label.appendChild(where)}
            const breakdown=document.createElement('span');breakdown.style.cssText='display:grid;grid-template-columns:minmax(0,1fr) auto auto;column-gap:8px;row-gap:5px;margin-top:8px;font-size:12px;font-variant-numeric:tabular-nums';
            const allowance=length-physical,rate=Number(D.manifest.roadmap_corner_bonus_m);
            [['raw distance',physical.toFixed(2)+' m',physical],['+corner bonus',(corners!==null&&Number.isFinite(rate)?corners+'×'+rate+'m = ':'')+allowance.toFixed(2)+' m',allowance],['total',length.toFixed(2)+' m',length]].forEach(([name,amount,value],row)=>{
                [name,amount,''].forEach((display,column)=>{const cell=document.createElement('span');cell.textContent=display;cell.style.whiteSpace='nowrap';if(column)cell.style.textAlign='right';if(row===2){cell.style.borderTop='1px solid currentColor';cell.style.paddingTop='6px';cell.style.fontWeight='600'}if(column===2&&row!==1){cell.dataset.distance=value;cell.title='Drone communication ranges'}breakdown.appendChild(cell)});
            });label.appendChild(breakdown);panel.appendChild(label)});
        updateRoadmapRanges();
    }
}
function cuboidLines(lo,hi,color){let c=[[lo[0],lo[1],lo[2]],[hi[0],lo[1],lo[2]],[hi[0],hi[1],lo[2]],[lo[0],hi[1],lo[2]],[lo[0],lo[1],hi[2]],[hi[0],lo[1],hi[2]],[hi[0],hi[1],hi[2]],[lo[0],hi[1],hi[2]]],e=[[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]],p=[];e.forEach(q=>p.push(c[q[0]],c[q[1]],null));return {type:'scatter3d',mode:'lines',x:p.map(v=>v&&v[0]),y:p.map(v=>v&&v[1]),z:p.map(v=>v&&v[2]),line:{color,width:7},hoverinfo:'skip'}}
function cuboidMesh(lo,hi){let p=[[lo[0],lo[1],lo[2]],[hi[0],lo[1],lo[2]],[hi[0],hi[1],lo[2]],[lo[0],hi[1],lo[2]],[lo[0],lo[1],hi[2]],[hi[0],lo[1],hi[2]],[hi[0],hi[1],hi[2]],[lo[0],hi[1],hi[2]]];return {type:'mesh3d',x:p.map(v=>v[0]),y:p.map(v=>v[1]),z:p.map(v=>v[2]),i:CUBE_FACES.map(v=>v[0]),j:CUBE_FACES.map(v=>v[1]),k:CUBE_FACES.map(v=>v[2]),color:'#f97316',opacity:.5,flatshading:true,hoverinfo:'skip',lighting:{ambient:.45,diffuse:.75,specular:.25,roughness:.65,fresnel:.08},lightposition:{x:80,y:40,z:120}}}
function roadmapBuildingCount(layout,g){
    if(!g?.solid_min||g.solid_min.length>layout.obstacle_min.length)return null;
    const key=(lo,hi)=>[...lo,...hi].map(value=>Math.round(value*1000)).join(',');
    const expected=g.solid_min.map((lo,i)=>key(lo,g.solid_max[i])).sort();
    const actual=layout.obstacle_min.slice(0,expected.length).map((lo,i)=>key(lo,layout.obstacle_max[i])).sort();
    return expected.every((value,i)=>value===actual[i])?expected.length:null;
}
function roadmapOrangeTraces(layout,start=0,buildingCount=0){
    const tr=[],g=D.building,cell=g?.cell_size_m,opacity=1-(+$('wallTransparency').value/100);
    if(opacity<=0)return tr;
    const boxKey=(lo,hi)=>[...lo,...hi].map(value=>Math.round(value*1000)).join(',');
    const boxStoreys=new Map([...(g?.walls||[]),...(g?.floors||[])].map(({lo,hi,storey})=>[boxKey(lo,hi),storey]));
    const add=(lo,hi)=>{const mesh=cuboidMesh(lo,hi);mesh.opacity=opacity;tr.push(mesh);if($('showCellGrid').checked){const lines=cuboidLines(lo,hi,'rgba(255,190,100,.8)');lines.opacity=opacity;tr.push(lines)}};
    layout.obstacle_min.forEach((lo,i)=>{
        if(i<start)return;
        const hi=layout.obstacle_max[i],key=boxKey(lo,hi),storey=boxStoreys.get(key)??(cell?Math.max(0,Math.min(g.layers-1,Math.floor((lo[2]+hi[2])/(2*cell)))):0);
        if(g&&!visibleStoreys[storey])return;
        add(lo,hi);
    });
    if(start===0&&buildingCount&&g){
        if($('showOuterWalls').checked)g.walls.forEach(({lo,hi,storey,outer})=>{if(outer&&visibleStoreys[storey])add(lo,hi)});
        if($('showRoof').checked)g.roofs.forEach(({lo,hi,storey})=>{if(visibleStoreys[storey])add(lo,hi)});
    }
    return tr;
}
function drawRoadmap(){
    ensureRoadmapUi();const index=+$('roadmapLayout').value||0,layout=D.layouts[index],tr=[boxTrace(D.manifest.world_size_m)];
    const buildingCount=roadmapBuildingCount(layout,D.building);
    const orangeControl=$('roadmapOrangeGeometry');
    if(buildingCount===null){orangeControl.checked=true;orangeControl.disabled=true}
    else if(orangeControl.disabled){orangeControl.checked=false;orangeControl.disabled=false}
    $('buildingSource').textContent=buildingCount===null?'Building geometry unavailable or does not match this roadmap; showing orange obstacle boxes.':'Geometry: '+D.building.source+'. Visibility controls do not affect communication checks.';
    if($('roadmapOrangeGeometry').checked||buildingCount===null)tr.push(...roadmapOrangeTraces(layout,0,buildingCount||0));
    else{tr.push(...buildingTraces());tr.push(...roadmapOrangeTraces(layout,buildingCount,buildingCount))}
    if($('showRoadmapEdges').checked){const points=[];layout.edges.forEach(e=>points.push(layout.vertices[e[0]],layout.vertices[e[1]],[null,null,null]));tr.push(lineTrace(points,'rgba(34,211,238,.2)',2))}
    if($('showRoadmapNodes').checked)tr.push({type:'scatter3d',mode:'markers',x:layout.vertices.map(v=>v[0]),y:layout.vertices.map(v=>v[1]),z:layout.vertices.map(v=>v[2]),marker:{size:4,color:'#22d3ee'}});
    if(!roadmapPairMode)tr.push({type:'scatter3d',mode:'markers+text',x:[layout.base[0],layout.target[0]],y:[layout.base[1],layout.target[1]],z:[layout.base[2],layout.target[2]],text:['START','TARGET'],marker:{size:9,color:['#60a5fa','#fb7185']}});
    roadmapPaths.forEach(({path,length,base,target,rank},i)=>{if($('showRoute'+i).checked){const color='hsl('+(70+i*55)+' 85% 60%)',trace=lineTrace(path,color,7);trace.name='Path '+(rank??i+1)+' · '+length.toFixed(2)+' m';tr.push(trace);if(roadmapPairMode)for(const [point,label,symbol] of [[base,'B'+rank,'circle'],[target,'T'+rank,'diamond']])tr.push({type:'scatter3d',mode:'markers+text',x:[point[0]],y:[point[1]],z:[point[2]],text:[label],textposition:'top center',textfont:{color,size:11},marker:{size:9,color,symbol},hovertemplate:label+'<extra></extra>'})}});
    return renderPlot(tr,'roadmap-camera',{showlegend:false});
}
let visibleStoreys=[],buildingVisibilityKey=null;
function setupBuildingVisibility(keep=false){
    const artifact=D||H,g=artifact.building,key=artifact.manifest.map_name+':'+(g?.layers||0),panel=$('storeyVisibility');
    if(keep&&key===buildingVisibilityKey)return;
    buildingVisibilityKey=key;visibleStoreys=Array.from({length:g?.layers||0},()=>true);panel.replaceChildren();
    visibleStoreys.forEach((checked,z)=>{const label=document.createElement('label'),input=document.createElement('input');label.className='layer-control';input.type='checkbox';input.checked=checked;input.onchange=()=>{visibleStoreys[z]=input.checked;redrawBuildingScene()};label.append(input,document.createTextNode('Storey '+(z+1)));panel.appendChild(label)});
    $('showOuterWalls').checked=false;$('showRoof').checked=false;
    $('showOuterWalls').disabled=!g;$('showRoof').disabled=!g;
    $('buildingSource').textContent=g?'Geometry: '+g.source+'. Visibility controls do not affect communication checks.':'Map geometry unavailable; roadmap uses orange obstacle boxes.';
}
function buildingTraces(){
    const g=(D||H)?.building;if(!g)return [];
    const walls=g.walls.filter(w=>visibleStoreys[w.storey]&&(!w.outer||$('showOuterWalls').checked)),buckets=new Map();
    const solidOpacity=1-(+$('wallTransparency').value/100);
    // Batch pieces of equal opacity rather than adding a trace per tile.
    const bucket=opacity=>{const key=opacity.toFixed(4);if(!buckets.has(key))buckets.set(key,{
        mesh:{type:'mesh3d',x:[],y:[],z:[],i:[],j:[],k:[],facecolor:[],opacity,flatshading:true,hoverinfo:'skip',lighting:{ambient:.65,diffuse:.7,specular:.12,roughness:.85},lightposition:{x:80,y:40,z:120}},
        grid:{type:'scatter3d',mode:'lines',x:[],y:[],z:[],opacity,line:{color:'#73818d',width:2},hoverinfo:'skip'}});return buckets.get(key)};
    const add=(lo,hi,color,stripAxis=-1,strip=0)=>{
        const opacity=solidOpacity;
        if(opacity<=0)return;const mesh=bucket(opacity).mesh,cube=cuboidMesh(lo,hi),offset=mesh.x.length;
        for(const axis of ['x','y','z'])mesh[axis].push(...cube[axis]);
        CUBE_FACES.forEach((face,index)=>{
            // Omit internal strip faces so transparency does not expose false partitions.
            if(stripAxis>=0){const lower=stripAxis===0?10:4,upper=stripAxis===0?6:8;if((strip>0&&index>=lower&&index<lower+2)||(strip<5&&index>=upper&&index<upper+2))return}
            mesh.i.push(offset+face[0]);mesh.j.push(offset+face[1]);mesh.k.push(offset+face[2]);mesh.facecolor.push(color);
        });
    };
    const outline=(lo,hi)=>{
        if(!$('showCellGrid').checked||solidOpacity<=0)return;
        const lines=cuboidLines(lo,hi,''),grid=bucket(solidOpacity).grid;
        for(const axis of ['x','y','z'])grid[axis].push(...lines[axis]);
    };
    for(const {lo,hi} of walls){
        const axis=hi[0]-lo[0]>hi[1]-lo[1]?0:1;
        for(let i=0;i<6;i++){
            const a=[...lo],b=[...hi];a[axis]=lo[axis]+(hi[axis]-lo[axis])*i/6;b[axis]=lo[axis]+(hi[axis]-lo[axis])*(i+1)/6;
            add(a,b,['#959b9c','#9da2a2','#979d9d'][i%3],axis,i);
        }
        outline(lo,hi);
    }
    for(const {lo,hi,storey} of g.floors||[]){if(!visibleStoreys[storey])continue;const shade=(Math.round(lo[0]+lo[1])%3+3)%3;add(lo,hi,['#252e39','#2c3540','#303946'][shade]);outline(lo,hi)}
    if($('showRoof').checked)for(const {lo,hi,storey} of g.roofs){if(!visibleStoreys[storey])continue;add(lo,hi,'#78868c');outline(lo,hi)}
    return [...buckets.values()].flatMap(({mesh,grid})=>[...(mesh.x.length?[mesh]:[]),...(grid.x.length?[grid]:[])]);
}
function redrawBuildingScene(){if(mode==='heatmap'&&H)return drawHeatmap();if(mode==='roadmap'&&D)return drawRoadmap();if(mode==='replay'&&D)return draw(frame)}
function updateWallAppearance(){
    $('wallTransparencyValue').textContent=$('wallTransparency').value+'%';
    redrawBuildingScene();
}
for(const id of ['showOuterWalls','showRoof','showCellGrid'])$(id).onchange=updateWallAppearance;
$('wallTransparency').oninput=updateWallAppearance;
$('roadmapOrangeGeometry').onchange=redrawBuildingScene;
function replayLinkTraces(f,p,active,b,t,commRadius,baseCommRadius,visualRadius){
    const n=p.length,nodes=[...p,b,t],base=n,target=n+1,adj=Array.from({length:n+2},()=>Array(n+2).fill(false));
    const omin=[...(D.building?.solid_min||[]),...(D.obstacle_min?.[f]||[])],omax=[...(D.building?.solid_max||[]),...(D.obstacle_max?.[f]||[])];
    const connect=(i,j)=>{adj[i][j]=adj[j][i]=true};
    const targetPresent=t&&(!D.target_present||D.target_present[f]);
    for(let i=0;i<n;i++)if(active[i]){
        for(let j=i+1;j<n;j++)if(active[j]&&distance3(p[i],p[j])<=commRadius&&!segmentBlocked(p[i],p[j],omin,omax))connect(i,j);
        if(distance3(p[i],b)<=baseCommRadius&&!segmentBlocked(b,p[i],omin,omax))connect(i,base);
        if(targetPresent&&(D.directly_sees_target?D.directly_sees_target[f][i]:distance3(p[i],t)<=visualRadius&&!segmentBlocked(p[i],t,omin,omax)))connect(i,target);
    }
    // Base and target are endpoints; only drones relay between components.
    const hopsFrom=start=>{const hops=Array(n+2).fill(Infinity),queue=[start];hops[start]=0;for(let k=0;k<queue.length;k++){const node=queue[k];if(node>=n&&node!==start)continue;adj[node].forEach((edge,next)=>{if(edge&&hops[next]===Infinity){hops[next]=hops[node]+1;queue.push(next)}})}return hops};
    const baseHops=hopsFrom(base),targetHops=hopsFrom(target),cb=D.connected_to_base?.[f]||baseHops.slice(0,n).map(Number.isFinite),ct=D.connected_to_target?.[f]||targetHops.slice(0,n).map(Number.isFinite);
    const complete=D.base_target_connected?Boolean(D.base_target_connected[f]):Number.isFinite(baseHops[target]),selectedEdges=new Set(),edgeKey=(i,j)=>Math.min(i,j)+':'+Math.max(i,j);
    // A held chain must highlight one complete minimum-hop base-target route.
    // Euclidean frontier tips can select a redundant branch after connection.
    if(complete){
        if(D.manifest.allow_redundancy_reward){
            const visit=(node,path,seen)=>{if(node===target){for(let i=1;i<path.length;i++)selectedEdges.add(edgeKey(path[i-1],path[i]));return}for(let next=0;next<n+2;next++)if(adj[node][next]&&!seen.has(next)){seen.add(next);path.push(next);visit(next,path,seen);path.pop();seen.delete(next)}};
            visit(base,[base],new Set([base]));
        }else if(Number.isFinite(targetHops[base])){
            let current=base;
            while(current!==target){const next=adj[current].findIndex((edge,j)=>edge&&targetHops[j]===targetHops[current]-1);if(next<0)break;selectedEdges.add(edgeKey(current,next));current=next}
        }
    }
    const traces=[];
    for(let i=0;i<n+2;i++)for(let j=i+1;j<n+2;j++)if(adj[i][j]){
        const selected=selectedEdges.has(edgeKey(i,j)), visual=j===target;
        const basePair=j<n&&cb[i]&&cb[j], targetPair=j<n&&ct[i]&&ct[j];
        let color=replayActorBlue;
        if(selected)color=replayChainColor;
        else if(visual||(targetPair&&!basePair))color=replayTargetAccent;
        else if(j===base||(basePair&&!targetPair))color=replayBaseLinkColor;
        const trace=lineTrace([nodes[i],nodes[j]],color,selected?6:3);
        trace.meta={linkKind:visual?'visual':'radio',selected};
        trace.opacity=selected?1:.8;
        traces.push(trace);
    }
    return traces;
}
function baseKnowsTarget(f,base){if(D.base_target_known)return Boolean(D.base_target_known[f]);for(let q=0;q<=f;q++){if(D.base_target_connected?.[q])return true;if(!D.base_target_connected&&D.connected_to_base&&D.connected_to_target&&D.active[q].some((on,i)=>on&&D.connected_to_base[q][i]&&D.connected_to_target[q][i]))return true}return false}
function renderKnownList(agentCount){
  const list=$('knownList');
  list.replaceChildren();
  for(let index=0;index<=agentCount;index++){
    const item=document.createElement('div'),label=document.createElement('span');
    item.className='known-item';
    label.textContent=index?'D'+index:'BASE';
    item.append(label);
    if(index){
      const progress=document.createElement('span');
      progress.className='dwell-indicator';
      progress.hidden=true;
      progress.setAttribute('role','progressbar');
      progress.setAttribute('aria-label','Drone '+index+' decommissioning');
      item.append(progress);
    }
    list.append(item);
  }
}
function droneDecommissionProgress(f,i){
  const settings=D.manifest.decommissioning,hold=settings?.decommission_hold_steps;
  if(!settings?.enabled||!Number.isInteger(hold)||hold<=0)return null;
  // The recorder clears dwell and parks the slot at spawn on the removal frame.
  const complete=Boolean(D.adapt_decommissioned?.[f]?.[i]);
  const steps=complete?hold:D.adapt_dwell?.[f]?.[i];
  if((!complete&&!D.active[f][i])||!Number.isFinite(steps)||steps<=0)return null;
  return {steps:Math.min(steps,hold),hold,complete};
}
function droneAnnotationOccluders(f){
  const boxes=[],g=D.building,opacity=1-(+$('wallTransparency').value/100);
  if(g&&+$('wallTransparency').value<100){
    boxes.push(...g.walls.filter(w=>visibleStoreys[w.storey]&&(!w.outer||$('showOuterWalls').checked)));
    boxes.push(...(g.floors||[]).filter(w=>visibleStoreys[w.storey]));
    if($('showRoof').checked)boxes.push(...(g.roofs||[]).filter(w=>visibleStoreys[w.storey]));
  }
  (D.obstacle_min?.[f]||[]).forEach((lo,i)=>boxes.push({lo,hi:D.obstacle_max[f][i],opacity:.5}));
  return {mins:boxes.map(b=>b.lo),maxs:boxes.map(b=>b.hi),opacities:boxes.map(b=>b.opacity??opacity)};
}
function installDroneAnnotationOcclusion(scene){
  if(!scene?.drawAnnotations)return;
  if(!scene.__droneOcclusionInstalled){
    const drawAnnotations=scene.drawAnnotations;
    scene.drawAnnotations=function(current){
      const masks=layoutDroneAnnotations(current);
      const result=drawAnnotations.call(this,current);
      applyDroneAnnotationMasks(current,masks);
      return result;
    };
    scene.__droneOcclusionInstalled=true;
  }
  scene.drawAnnotations(scene);
}
function droneLabelHull(points){
  const sorted=points.slice().sort((a,b)=>a[0]-b[0]||a[1]-b[1]);
  if(sorted.length<3)return [];
  const cross=(o,a,b)=>(a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0]);
  const lower=[],upper=[];
  for(const p of sorted){while(lower.length>1&&cross(lower.at(-2),lower.at(-1),p)<=0)lower.pop();lower.push(p)}
  for(const p of sorted.slice().reverse()){while(upper.length>1&&cross(upper.at(-2),upper.at(-1),p)<=0)upper.pop();upper.push(p)}
  return lower.slice(0,-1).concat(upper.slice(0,-1));
}
function clipDroneLabelPolygon(polygon,axis,bound,keepGreater){
  const output=[];
  for(let i=0;i<polygon.length;i++){
    const a=polygon[i],b=polygon[(i+1)%polygon.length],insideA=keepGreater?a[axis]>=bound:a[axis]<=bound,insideB=keepGreater?b[axis]>=bound:b[axis]<=bound;
    if(insideA)output.push(a);
    if(insideA!==insideB){const t=(bound-a[axis])/(b[axis]-a[axis]);output.push(a.map((n,k)=>n+t*(b[k]-n)))}
  }
  return output;
}
function layoutDroneAnnotations(scene){
  const entries=[],masks=[];
  for(const [index,ann] of (scene.fullSceneLayout.annotations||[]).entries()){
    if(!/^drone-(?:name|dwell)-\d+$/.test(ann.name||''))continue;
    ann.visible=true;entries.push({ann,index});
  }
  const params=scene.glplot.cameraParams,m=params?.model,v=params?.view,projection=params?.projection;
  if(!entries.length||!m||!v||!projection)return masks;
  const size=scene.fullLayout._size,domain=scene.fullSceneLayout.domain;
  const left=size.l+domain.x[0]*size.w,top=size.t+(1-domain.y[1])*size.h,width=size.w*(domain.x[1]-domain.x[0]),height=size.h*(domain.y[1]-domain.y[0]);
  if(!width||!height)return masks;
  const toView=point=>{
    const model=point.map((n,k)=>n*scene.dataScale[k]*m[k*5]+m[12+k]);
    return [0,1,2].map(k=>v[k]*model[0]+v[4+k]*model[1]+v[8+k]*model[2]+v[12+k]);
  };
  const project=point=>{
    const clip=[0,1,2,3].map(k=>projection[k]*point[0]+projection[4+k]*point[1]+projection[8+k]*point[2]+projection[12+k]);
    return [left+(clip[0]/clip[3]+1)*width/2,top+(1-clip[1]/clip[3])*height/2];
  };
  const {mins=[],maxs=[],opacities=[]}=scene.graphDiv.__droneAnnotationOccluders||{};
  const boxes=mins.map((lo,i)=>{const hi=maxs[i],vertices=[];for(let k=0;k<8;k++)vertices.push(toView([k&1?hi[0]:lo[0],k&2?hi[1]:lo[1],k&4?hi[2]:lo[2]]));return {vertices,opacity:opacities[i]??1}});
  const edges=[];for(let i=0;i<8;i++)for(const bit of [1,2,4])if(!(i&bit))edges.push([i,i|bit]);
  const near=-(scene.glplot.zNear||.01)*1.001,cache=new Map();
  for(const {ann,index} of entries){
    // World anchors are chosen when the drone moves, never by this camera pass.
    const viewPoint=toView([ann.x,ann.y,ann.z]),key=viewPoint[2].toFixed(6);
    let polygons=cache.get(key);
    if(!polygons){
      polygons=[];
      // Clip the displayed solids to the space in front of this billboard.
      // The resulting projected silhouettes partially cover its actual glyphs.
      for(const {vertices,opacity} of boxes){
        const far=viewPoint[2]+1e-5;
        if(far>=near||opacity<=0)continue;
        const clipped=vertices.filter(p=>p[2]>=far&&p[2]<=near);
        for(const [a,b] of edges)for(const z of [far,near]){
          const p=vertices[a],q=vertices[b],dz=q[2]-p[2];
          if(Math.abs(dz)<1e-12)continue;
          const t=(z-p[2])/dz;
          if(t>=0&&t<=1)clipped.push(p.map((n,k)=>n+t*(q[k]-n)));
        }
        let hull=droneLabelHull(clipped.map(project).filter(p=>p.every(Number.isFinite)));
        for(const [axis,bound,greater] of [[0,left,true],[0,left+width,false],[1,top,true],[1,top+height,false]])hull=clipDroneLabelPolygon(hull,axis,bound,greater);
        if(hull.length>2)polygons.push({points:hull,opacity});
      }
      cache.set(key,polygons);
    }
    masks.push({index,ann,polygons});
  }
  return masks;
}
// A half-radius stroke covers a full disc. Its normalized dash length is the
// recorded dwell fraction, starting at twelve o'clock and growing clockwise.
function updateDwellPie(parent,fraction,size){
  const ns='http://www.w3.org/2000/svg';
  let svg=parent.querySelector('svg.dwell-pie');
  if(!svg){
    svg=document.createElementNS(ns,'svg');
    svg.setAttribute('class','dwell-pie');svg.setAttribute('aria-hidden','true');
    svg.setAttribute('viewBox','0 0 20 20');
    const disc=document.createElementNS(ns,'circle'),sector=document.createElementNS(ns,'circle');
    for(const circle of [disc,sector]){circle.setAttribute('cx','10');circle.setAttribute('cy','10')}
    disc.setAttribute('r','10');disc.setAttribute('fill','#cbd5e1');
    sector.setAttribute('r','5');sector.setAttribute('fill','none');sector.setAttribute('stroke',replayActorBlue);
    sector.setAttribute('stroke-width','10');sector.setAttribute('pathLength','1');
    sector.setAttribute('transform','rotate(-90 10 10)');
    svg.append(disc,sector);parent.append(svg);
  }
  svg.setAttribute('width',size);svg.setAttribute('height',size);
  svg.lastElementChild.setAttribute('stroke-dasharray',fraction>=1?'none':fraction+' 1');
  return svg;
}
function downloadScenePng(graph){
  const full=graph._fullLayout,layer=full._infolayer.node();
  const pies=Array.from(layer.querySelectorAll('svg.dwell-pie'));
  if(!pies.length)return Plotly.downloadImage(graph,{format:'png'});
  // Plotly rebuilds its graph for a download. Supply the live pies and their
  // wall masks as one native layout image, at the same camera and resolution.
  const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
  svg.setAttribute('width',full.width);svg.setAttribute('height',full.height);
  const masks=layer.ownerSVGElement.querySelector('defs[data-drone-label-masks]');
  if(masks)svg.append(masks.cloneNode(true));
  for(const pie of pies)svg.append(pie.closest('.annotation-scene').cloneNode(true));
  const source='data:image/svg+xml;charset=utf-8,'+encodeURIComponent(new XMLSerializer().serializeToString(svg));
  const size=full._size,overlay={source,xref:'paper',yref:'paper',x:-size.l/size.w,y:1+size.t/size.h,
    sizex:full.width/size.w,sizey:full.height/size.h,sizing:'stretch',layer:'above'};
  const layout=structuredClone(graph.layout);
  layout.images=[...(layout.images||[]),overlay];
  layout.scene.camera=full.scene._scene.getCamera();
  return Plotly.downloadImage({data:structuredClone(graph.data),layout},
    {format:'png',width:full.width,height:full.height});
}
function applyDroneAnnotationMasks(scene,masks){
  const svgNS='http://www.w3.org/2000/svg',layer=scene.fullLayout._infolayer.node(),svg=layer.ownerSVGElement;
  let defs=svg.querySelector('defs[data-drone-label-masks="'+scene.id+'"]');
  if(!defs){defs=document.createElementNS(svgNS,'defs');defs.setAttribute('data-drone-label-masks',scene.id);svg.appendChild(defs)}
  defs.replaceChildren();
  for(const {index,ann,polygons} of masks){
    const group=layer.querySelector('.annotation-'+scene.id+'[data-index="'+index+'"]');
    if(!group)continue;
    if(ann.name.startsWith('drone-dwell-')){
      // Use Plotly's projected annotation rectangle so the pie follows the drone
      // during orbit, zoom and export, including partial occlusion by walls.
      const rect=group.querySelector('rect.bg');
      if(rect){
        const [steps,hold]=ann.text.split('/').map(Number);
        const pie=updateDwellPie(rect.parentNode,steps/hold,ann.width);
        pie.setAttribute('x',rect.x.baseVal.value+(rect.width.baseVal.value-ann.width)/2);
        pie.setAttribute('y',rect.y.baseVal.value+(rect.height.baseVal.value-ann.height)/2);
      }
    }else{
      group.querySelector('svg.dwell-pie')?.remove();
    }
    if(!polygons.length){group.removeAttribute('mask');continue}
    const maskID='drone-label-mask-'+scene.fullLayout._uid+'-'+scene.id+'-'+index,mask=document.createElementNS(svgNS,'mask');
    mask.id=maskID;mask.setAttribute('maskUnits','userSpaceOnUse');mask.setAttribute('x','0');mask.setAttribute('y','0');mask.setAttribute('width',scene.fullLayout.width);mask.setAttribute('height',scene.fullLayout.height);mask.style.maskType='luminance';
    const background=document.createElementNS(svgNS,'rect');background.setAttribute('width',scene.fullLayout.width);background.setAttribute('height',scene.fullLayout.height);background.setAttribute('fill','white');mask.appendChild(background);
    const paths=new Map();
    for(const polygon of polygons){const d='M'+polygon.points.map(p=>p.map(n=>n.toFixed(2)).join(',')).join('L')+'Z';paths.set(polygon.opacity,(paths.get(polygon.opacity)||'')+d)}
    for(const [opacity,d] of paths){const path=document.createElementNS(svgNS,'path');path.setAttribute('d',d);path.setAttribute('fill','black');path.setAttribute('fill-opacity',opacity);mask.appendChild(path)}
    defs.appendChild(mask);
    group.setAttribute('mask','url(#'+maskID+')');
  }
}
function droneAnnotationPlacement(f,i,point){
  const g=D.building,size=D.manifest.world_size_m||[20,20,20],padding=.18;
  const distance=Math.max(.65,Math.min(1.25,(g?.cell_size_m||D.manifest.cell_size_m||3)*.4));
  const solids=[...(g?.walls||[]),...(g?.floors||[]),...(g?.roofs||[])];
  (D.obstacle_min?.[f]||[]).forEach((lo,k)=>solids.push({lo,hi:D.obstacle_max[f][k]}));
  const directions=[[2,1],[2,-1],[0,1],[0,-1],[1,1],[1,-1]];
  const clearance=directions.map(([axis,sign])=>{
    let free=(sign>0?size[axis]-point[axis]:point[axis])-padding;
    for(const {lo,hi} of solids){
      if([0,1,2].some(k=>k!==axis&&(point[k]<lo[k]-padding||point[k]>hi[k]+padding)))continue;
      if(sign>0?hi[axis]<=point[axis]:lo[axis]>=point[axis])continue;
      const near=sign>0?lo[axis]-padding-point[axis]:point[axis]-hi[axis]-padding;
      const far=sign>0?hi[axis]+padding-point[axis]:point[axis]-lo[axis]+padding;
      if(far>=0)free=Math.min(free,Math.max(0,near));
    }
    return Math.max(0,free);
  });
  const cache=droneAnnotationPlacement.cache||(droneAnnotationPlacement.cache=new WeakMap());
  if(!cache.has(D))cache.set(D,new Map());
  const choices=cache.get(D),previous=choices.get(i);
  let chosen=clearance.findIndex(free=>free>=distance);
  if(chosen<0)chosen=clearance.indexOf(Math.max(...clearance));
  // Hysteresis depends only on physical clearance, not on the viewing angle.
  if(previous!==undefined&&clearance[previous]>=distance&&(chosen!==0||clearance[0]<distance+.2))chosen=previous;
  choices.set(i,chosen);
  const [axis,sign]=directions[chosen],reach=Math.min(distance,clearance[chosen]);
  return point.map((n,k)=>n+(k===axis?sign*reach*.4:0));
}
function droneSceneAnnotations(f,p,active,showLabels,pieSize){
  const annotations=[];
  active.forEach((isActive,i)=>{
    const progress=droneDecommissionProgress(f,i);
    if((!isActive&&!progress?.complete)||(!showLabels&&!progress))return;
    const point=isActive?p[i]:(D.active[f-1]?.[i]?D.position[f-1][i]:D.adapt_zone_center?.[f]);
    if(!point)return;
    const [x,y,z]=droneAnnotationPlacement(f,i,point);
    const anchor={x,y,z,showarrow:false,xanchor:'center',yanchor:'middle',captureevents:false,borderpad:0,borderwidth:0};
    if(showLabels)annotations.push({...anchor,name:'drone-name-'+i,text:'<b>D'+(i+1)+'</b>',font:{family:'Arial,sans-serif',size:16,color:'#f8fafc'}});
    if(progress){
      annotations.push({...anchor,name:'drone-dwell-'+i,yshift:showLabels?-(10+pieSize/2):0,width:pieSize,height:pieSize,
        text:progress.steps+'/'+progress.hold,font:{size:1,color:'rgba(0,0,0,0)'}});
    }
  });
  return annotations;
}
function updateAdaptiveInspector(f){
  const hasDeployment=D.manifest.decommissioning?.enabled;
  $('knownList').querySelectorAll('.known-item').forEach((item,index)=>{
    if(!index)return;
    const i=index-1,progress=droneDecommissionProgress(f,i),indicator=item.querySelector('.dwell-indicator');
    item.hidden=Boolean(hasDeployment&&!D.active[f][i]&&!progress?.complete);
    const id=D.adapt_ids?.[progress?.complete?f-1:f]?.[i];
    item.title=hasDeployment&&id>=0?'Lifetime ID '+id:'';
    item.firstChild.textContent=progress?'D'+index+' · '+(progress.complete?'Decommissioned':'Decommissioning')+' '+progress.steps+'/'+progress.hold:'D'+index;
    indicator.hidden=!progress;
    if(progress){
      indicator.setAttribute('aria-valuemax',progress.hold);
      indicator.setAttribute('aria-valuenow',progress.steps);
      updateDwellPie(indicator,progress.steps/progress.hold,+$('pieSize').value);
    }
  });
}
function updateKnownList(agentKnown,baseKnown){let statuses=[baseKnown,...agentKnown];$('knownList').querySelectorAll('.known-item').forEach((item,i)=>item.classList.toggle('known',Boolean(statuses[i])));updateAdaptiveInspector(frame)}
const rewardDebugPanel=document.createElement('div');rewardDebugPanel.className='reward-debug-panel';
$('relativeRewardPlot').replaceWith(rewardDebugPanel);
rewardDebugPanel.innerHTML='<div class="reward-debug-controls"><label>View <select id="rewardDebugMode"><option value="breakdown" selected>Reward breakdown</option><option value="relative">Relative advantage</option></select></label><label id="rewardDroneControl">Drone <select id="rewardDebugDrone" aria-label="Drone for reward breakdown"></select></label></div><div id="relativeRewardPlot" class="reward-chart"></div><div id="rewardComponentLegend" aria-label="Reward component legend"></div>';
const REWARD_COMPONENT_STYLES={exploration_reward:['Exploration reward','#22d3ee'],collision_reward:['Collision reward','#f87171'],base_reporter_reward:['Base reporter reward','#fbbf24'],target_delivery_reward:['Target delivery reward','#60a5fa'],time_presure_reward:['Time pressure reward','#94a3b8'],gap_reward:['Closed-gap reward','#4ade80'],peer_informing_reward:['Peer informing reward','#a78bfa'],success_reward:['Success reward','#a3e635'],useless_agent_at_success_reward:['Useless agent at success reward','#fb7185'],useless_agent_at_success_all_agents_reward:['Useless agents · all agents reward','#f97316'],no_movement_termination_penalty:['No movement termination penalty','#d97706'],chain_efficiency_reward:['Chain efficiency reward','#2dd4bf'],decommission_reward:['Decommission reward','#c084fc'],all_decommissioned_penalty:['All decommissioned penalty','#b91c1c'],reward_by_reference:['Reference reward','#e879f9']};
Object.assign(REWARD_COMPONENT_STYLES,{
    non_contributor_return_reward:['Surplus return reward','#38bdf8'],
    non_contributor_departure_reward:['Surplus departure reward','#f43f5e'],
    non_contributor_decommission_reward:['Surplus decommission reward','#818cf8']
});
const REWARD_COLORS=['#60a5fa','#fb7185','#4ade80','#fbbf24','#a78bfa','#22d3ee','#f472b6','#fb923c','#a3e635','#c084fc'];
let rewardPlotData=null;
function prepareRewardPlots(data){
    const terms=data.reward_terms,agents=data.manifest.agents||data.position?.[0]?.length;
    if(!Array.isArray(terms)||!terms.length||!agents||!Array.isArray(terms[0])||terms[0].length!==agents)return null;
    const steps=terms.map((_,i)=>Number.isFinite(Number(data.step?.[i]))?Number(data.step[i]):i);
    const agentIndices=Array.from({length:agents},(_,i)=>i).filter(i=>!Array.isArray(data.active)||data.active.some(row=>Boolean(row?.[i])));
    const absolute=[],relative=[],perStep=[],relativeStep=[];let running=Array(agents).fill(0),relativeRunning=Array(agents).fill(0);
    for(const row of terms){
        const values=row.map(entry=>Array.isArray(entry)?entry.flat(Infinity).reduce((sum,value)=>sum+Number(value),0):Number(entry));
        const minimum=Math.min(...values),stepRelative=values.map(value=>value-minimum);
        running=running.map((value,i)=>value+values[i]);relativeRunning=relativeRunning.map((value,i)=>value+values[i]-minimum);
        absolute.push([...running]);relative.push([...relativeRunning]);perStep.push(values);relativeStep.push(stepRelative);
    }
    const names=data.manifest.reward_component_names,components=data.reward_components;
    const hasComponents=Array.isArray(names)&&names.length>0&&Array.isArray(components)&&components.length===terms.length&&components.every(row=>Array.isArray(row)&&row.length===agents&&row.every(values=>Array.isArray(values)&&values.length===names.length&&values.every(Number.isFinite)));
    return {steps,absolute,relative,perStep,relativeStep,agents,agentIndices,componentNames:hasComponents?names:null,components:hasComponents?components:null,componentCache:new Map()};
}
function renderRewardLegend(){const legend=$('rewardPlotLegend');legend.replaceChildren();if(!rewardPlotData)return;for(const i of rewardPlotData.agentIndices){const item=document.createElement('span'),swatch=document.createElement('i');item.className='reward-key';swatch.style.background=REWARD_COLORS[i%REWARD_COLORS.length];item.append(swatch,'D'+(i+1));legend.appendChild(item)}}
function rewardAxisRange(rows,agentIndices){let lo=0,hi=0;for(const row of rows)for(const i of agentIndices){const value=row[i];lo=Math.min(lo,value);hi=Math.max(hi,value)}const padding=Math.max((hi-lo)*.08,.1);return [lo-padding,hi+padding]}
function rewardUnavailable(element,message){if(element._fullLayout)Plotly.purge(element);element.__rewardData=null;element.classList.add('reward-unavailable');element.textContent=message}
function updateRewardDroneOptions(currentFrame){
    const select=$('rewardDebugDrone'),active=D.active?.[currentFrame]||[];
    const indices=rewardPlotData.agentIndices.filter(i=>Boolean(active[i]));
    const key=indices.join(',');
    if(select.dataset.activeDrones!==key||select.options.length!==indices.length){const previous=select.value;select.replaceChildren(...indices.map(i=>{const option=document.createElement('option');option.value=String(i);option.textContent='D'+(i+1);return option}));if(indices.some(i=>String(i)===previous))select.value=previous;select.dataset.activeDrones=key}
    select.disabled=!indices.length;return indices.length?Number(select.value):null;
}
function rewardComponentSeries(data,drone){
    if(data.componentCache.has(drone))return data.componentCache.get(drone);
    const indices=data.componentNames.map((_,index)=>index).filter(index=>data.components.some(row=>row[drone][index]!==0));
    const series=indices.map(index=>{const name=data.componentNames[index];let running=0;const cumulative=data.components.map(row=>running+=row[drone][index]);const [label,color]=REWARD_COMPONENT_STYLES[name]||[name.replaceAll('_',' '),REWARD_COLORS[index%REWARD_COLORS.length]];return {name,label,color,index,cumulative}});
    data.componentCache.set(drone,series);return series;
}
function componentLegend(series){const legend=$('rewardComponentLegend');legend.replaceChildren();for(const {label,color} of series){const item=document.createElement('span'),swatch=document.createElement('i');item.className='reward-key';swatch.style.background=color;item.append(swatch,label);legend.appendChild(item)}}
async function paintRewardBreakdown(currentFrame,data,common,options){
    const element=$('relativeRewardPlot'),drone=updateRewardDroneOptions(currentFrame);
    if(!data.components){$('rewardComponentLegend').replaceChildren();rewardUnavailable(element,'Data not available (legacy replay)');return}
    if(drone===null){$('rewardComponentLegend').replaceChildren();rewardUnavailable(element,'No active drones at this step.');return}
    element.classList.remove('reward-unavailable');if(!element._fullLayout)element.replaceChildren();
    const series=rewardComponentSeries(data,drone),x=data.steps.slice(0,currentFrame+1),traces=[];
    const positive=Array(x.length).fill(0),negative=Array(x.length).fill(0);
    for(const item of series){
        const values=item.cumulative.slice(0,currentFrame+1),customdata=values.map((value,f)=>[value,data.components[f][drone][item.index]]);
        for(const sign of [1,-1]){
            const y=values.map(value=>sign>0?Math.max(value,0):Math.min(value,0));
            if(!y.some(value=>value!==0))continue;
            const bounds=sign>0?positive:negative;y.forEach((value,i)=>bounds[i]+=value);
            traces.push({type:'scatter',mode:'lines',name:item.label,x,y,customdata,stackgroup:sign>0?'rewards':'penalties',line:{color:item.color,width:.7},fillcolor:item.color,hoveron:'fills',text:item.label,hoverinfo:'text',hovertemplate:item.label+'<extra></extra>'});
        }
    }
    componentLegend(series);
    const bounds=positive.map((value,i)=>[negative[i],value]),range=rewardAxisRange(bounds,[0,1]);
    await Plotly.react(element,traces,{...common,hovermode:'closest',title:{text:'Cumulative reward components · D'+(drone+1),font:{size:12,color:'#e5eefc'},x:0,xanchor:'left'},yaxis:{...common.yaxis,range}},options);element.__rewardData=null;
}
async function paintRewardPlots(currentFrame){
    if(mode!=='replay'||$('rewardPlots').classList.contains('hidden'))return Promise.resolve();
    const data=rewardPlotData;
    const breakdown=$('rewardDebugMode').value==='breakdown';$('rewardDroneControl').classList.toggle('hidden',!breakdown);$('rewardComponentLegend').classList.toggle('hidden',!breakdown);
    const debugPlot=$('relativeRewardPlot');if(debugPlot.__rewardMode!==breakdown){if(debugPlot._fullLayout)Plotly.purge(debugPlot);debugPlot.__rewardData=null;debugPlot.__rewardMode=breakdown}
    if(!data){$('rewardDebugDrone').replaceChildren();$('rewardDebugDrone').disabled=true;$('rewardComponentLegend').replaceChildren();for(const id of ['absoluteRewardPlot','relativeRewardPlot'])rewardUnavailable($(id),id==='relativeRewardPlot'&&breakdown?'Data not available (legacy replay)':'Per-agent reward data is unavailable for this replay.');return}
    const x=data.steps.slice(0,currentFrame+1),xEnd=data.steps[data.steps.length-1],xStart=data.steps[0],xRange=[xStart,Math.max(xStart+1,xEnd)];
    const common={paper_bgcolor:'#0c1422',plot_bgcolor:'#0c1422',font:{color:'#91a4c3',size:10},margin:{l:62,r:12,t:23,b:25},showlegend:false,hovermode:'x unified',xaxis:{title:{text:'Step',font:{size:10}},range:xRange,gridcolor:'#26344d',zeroline:false,tickfont:{size:10}},yaxis:{gridcolor:'#26344d',zerolinecolor:'#52627b',tickfont:{size:10}}};
    const options={responsive:true,displaylogo:false,displayModeBar:false};
    const plots=[['absoluteRewardPlot',data.absolute,'Cumulative reward · drones',data.perStep]];
    if(!breakdown)plots.push(['relativeRewardPlot',data.relative,'Relative advantage · above step minimum',data.relativeStep]);
    const jobs=plots.map(([id,rows,title,changes])=>{
        const element=$(id);element.classList.remove('reward-unavailable');
        if(!element._fullLayout)element.replaceChildren();
        const traces=data.agentIndices.map(i=>({type:'scatter',mode:'lines',name:'D'+(i+1),x,y:rows.slice(0,currentFrame+1).map(row=>row[i]),customdata:changes.slice(0,currentFrame+1).map(row=>row[i]),line:{color:REWARD_COLORS[i%REWARD_COLORS.length],width:1.2},hovertemplate:'D'+(i+1)+' · step %{x}<br>Cumulative %{y:.2f}<br>This step %{customdata:.2f}<extra></extra>'}));
        const range=rewardAxisRange(rows.slice(0,currentFrame+1),data.agentIndices);
        if(element.__rewardData===data&&element._fullLayout&&element.data.length===traces.length)return Plotly.update(element,{x:traces.map(trace=>trace.x),y:traces.map(trace=>trace.y),customdata:traces.map(trace=>trace.customdata)},{'yaxis.range':range});
        return Plotly.react(element,traces,{...common,title:{text:title,font:{size:12,color:'#e5eefc'},x:0,xanchor:'left'},yaxis:{...common.yaxis,range}},options).then(()=>{element.__rewardData=data});
    });
    if(breakdown)jobs.push(paintRewardBreakdown(currentFrame,data,common,options));
    return Promise.all(jobs);
}
let rewardRenderPromise=null,rewardRequestedFrame=null;
function renderRewardPlots(currentFrame){
    rewardRequestedFrame=currentFrame;
    if(!rewardRenderPromise)rewardRenderPromise=(async()=>{do{const requested=rewardRequestedFrame;rewardRequestedFrame=null;await paintRewardPlots(requested)}while(rewardRequestedFrame!==null)})().finally(()=>{rewardRenderPromise=null});
    return rewardRenderPromise;
}
$('rewardDebugMode').onchange=()=>renderRewardPlots(frame).then(resizeMainView);
$('rewardDebugDrone').onchange=()=>renderRewardPlots(frame);
function moveFrame(direction){if(mode==='replay'&&D){const result=draw(Math.max(0,Math.min(D.manifest.frames-1,frame+direction)));anchorPlayback(result)}}
$('timeline').addEventListener('keydown',event=>{if(event.key==='ArrowUp'){event.preventDefault();event.target.blur();setNavigationTrack('maps')}else if(event.key==='ArrowDown'){event.preventDefault();setNavigationTrack('frames')}});
function draw(f){if(!D)return;frame=+f;let p=D.position[f],active=D.active[f],known=D.target_known[f],tr=[],agents=p.filter((_,i)=>active[i]),b=D.base_position[f],t=D.target_position[f],visualRadius=D.manifest.visual_radius_m||4,commRadius=D.manifest.comm_radius_m||5,baseCommRadius=D.manifest.comm_radius_base_m||6,baseKnown=baseKnowsTarget(f,b);if($('showShell').checked)tr.push(boxTrace(D.manifest.world_size_m||[20,20,20]));tr.push(...buildingTraces());if(D.obstacle_min)D.obstacle_min[f].forEach((lo,i)=>{tr.push(cuboidMesh(lo,D.obstacle_max[f][i]));tr.push(cuboidLines(lo,D.obstacle_max[f][i],'rgba(255,190,100,.8)'))});if($('showReplayPath').checked&&replayPath){const path=replayPath.path,color='hsl(70 85% 60%)';tr.push(lineTrace(path,color,7));if($('showReplayPathNodes').checked&&path.length>2){const nodes=path.slice(1,-1);tr.push({type:'scatter3d',mode:'markers',x:nodes.map(v=>v[0]),y:nodes.map(v=>v[1]),z:nodes.map(v=>v[2]),marker:{size:5,color:'#22d3ee',line:{color:'#e5eefc',width:1}},hovertemplate:'Path waypoint<br>x=%{x:.2f}<br>y=%{y:.2f}<br>z=%{z:.2f}<extra></extra>'})}}if($('showVisualRange').checked&&agents.length)tr.push(sphereTrace(agents,visualRadius,'#fbbf24',+$('visualOpacity').value));if($('showCommRange').checked&&agents.length)tr.push(sphereTrace(agents,commRadius,'#a78bfa',+$('commOpacity').value));if($('showCommRange').checked)tr.push(sphereTrace([b],baseCommRadius,'#a78bfa',+$('commOpacity').value));updateKnownList(known,baseKnown);
if($('showDecommissionSphere').checked&&D.adapt_zone_valid?.[f]&&D.adapt_zone_center?.[f]&&D.manifest.decommissioning?.decommission_radius_m>0)tr.push(sphereTrace([D.adapt_zone_center[f]],D.manifest.decommissioning.decommission_radius_m,'#f97316',.18));
appendReplayActors(tr, p, active, known, b, baseKnown, D.target_present && !D.target_present[f] ? null : t);
if($('showLinks').checked)tr.push(...replayLinkTraces(f,p,active,b,t,commRadius,baseCommRadius,visualRadius));
if($('showCoverage').checked){let coverage=coverageTrace(D.coverage[f],D.manifest.coverage_voxel_size_m||D.manifest.cell_size_m||5,+$('coverageOpacity').value);if(coverage)tr.push(coverage)}
const renderPromise=renderPlot(tr,'replay-camera',{uirevision:'replay-camera',showlegend:false,sceneAnnotations:droneSceneAnnotations(f,p,active,$('showDroneLabels').checked,+$('pieSize').value),annotationOccluders:droneAnnotationOccluders(f)});
$('timeline').value=f;$('frame').textContent=f+'/'+(D.manifest.frames-1);$('frameSelection').textContent=f+'/'+(D.manifest.frames-1);$('previousFrame').disabled=f<=0;$('nextFrame').disabled=f>=D.manifest.frames-1;$('time').textContent=(f*D.manifest.dt).toFixed(1)+' s';let covered=D.coverage[f].flat(2),eligible=D.coverage_eligible?.flat(2),total=eligible?eligible.filter(Boolean).length:covered.length,cov=eligible?covered.filter((value,index)=>value&&eligible[index]).length:covered.filter(Boolean).length;$('coverage').textContent=(100*cov/Math.max(total,1)).toFixed(1)+'%';$('known').textContent=known.filter(Boolean).length;$('baseConn').textContent=D.connected_to_base[f].filter(Boolean).length;let successLabels={coverage:'SUCCESS: COVERAGE',discovery:'SUCCESS: VISUALLY FOUND',delivery:'SUCCESS: DELIVERED',chain_held:'SUCCESS: CHAIN HELD',chain_held_and_cleand_up:'SUCCESS: CHAIN HELD AND CLEANED UP'};$('status').textContent=D.success[f]?(successLabels[D.manifest.success_condition]||'SUCCESS'):D.base_target_connected[f]?'CHAIN HELD':known.some(Boolean)?'TARGET KNOWN':'EXPLORING';$('status').style.color=D.success[f]?'#a3e635':'#e5eefc';$('reward').textContent=D.reward_terms?D.reward_terms[f].flat().reduce((a,b)=>a+b,0).toFixed(2):'—';return Promise.all([renderPromise,renderRewardPlots(f)])}
function updateOpacityValue(input,output){$(output).textContent=(Math.round(1000*+$(input).value)/10)+'%'}
$('timeline').oninput=e=>{setNavigationTrack('frames');const result=draw(e.target.value);anchorPlayback(result)};
$('showRewardPlots').onchange=()=>{updateRewardPlotsVisibility();if($('showRewardPlots').checked)renderRewardPlots(frame)};
['showCoverage','showVisualRange','showCommRange','showLinks','showShell','showDecommissionSphere'].forEach(id=>$(id).onchange=()=>draw(frame));
[['coverageOpacity','coverageOpacityValue'],['visualOpacity','visualOpacityValue'],['commOpacity','commOpacityValue']].forEach(([input,output])=>{updateOpacityValue(input,output);$(input).oninput=()=>{updateOpacityValue(input,output);draw(frame)}});
Object.values(HEATMAP_CATEGORY_CONTROLS).forEach(id=>$(id).onchange=()=>{if(mode==='heatmap')drawHeatmap()});
$('copyHeatmapCommand').onclick=()=>{let command=$('heatmapCommand').value;if(command)navigator.clipboard.writeText(command).then(()=>{$('copyHeatmapCommand').textContent='Copied';setTimeout(()=>{$('copyHeatmapCommand').textContent='Copy command'},1200)})};
$('showDroneLabels').onchange=redrawReplayAppearance;
$('pieSize').oninput=()=>{$('pieSizeValue').textContent=$('pieSize').value+' px';redrawReplayAppearance()};
$('verticalPan').oninput=()=>{
    rememberCamera();
    const pose=camera||DEFAULT_CAMERA, z=-Number($('verticalPan').value)*sceneHeight()/100;
    applyCameraPose({...pose,center:{...pose.center,z},eye:{...pose.eye,z:pose.eye.z+(z-pose.center.z)}});
    $('verticalPanValue').textContent=$('verticalPan').value+'%';
};
$('cameraElevation').oninput=()=>{
    rememberCamera();
    const current=camera||DEFAULT_CAMERA,offset=cameraOffset(current),radius=Math.hypot(offset.x,offset.y,offset.z);
    const azimuth=Math.atan2(offset.y,offset.x),elevation=+$('cameraElevation').value*Math.PI/180,planar=radius*Math.cos(elevation);
    applyCameraPose({...current,eye:{x:current.center.x+planar*Math.cos(azimuth),y:current.center.y+planar*Math.sin(azimuth),z:current.center.z+radius*Math.sin(elevation)}});
    $('cameraElevationValue').textContent=$('cameraElevation').value+'°';
};
$('autoRotate').onchange=updateAutoRotate;$('rotateSpeed').oninput=()=>{$('rotateSpeedValue').textContent=$('rotateSpeed').value+'°/s'};
function stopPlayback(){playing=false;playbackEpoch++;clearTimeout(timer);timer=null;$('play').textContent='▶ Play'}
function playbackInterval(){return Math.max(1,1000*Number(D.manifest.dt)/Number($('speed').value))}
function schedulePlayback(epoch){
    if(!playing||epoch!==playbackEpoch)return;
    const interval=playbackInterval(),elapsed=performance.now()-playbackAnchorTime;
    const elapsedSteps=Math.floor(elapsed/interval),last=D.manifest.frames-1;
    const dueFrame=$('loopReplay').checked?(playbackAnchorFrame+elapsedSteps)%(last+1):Math.min(playbackAnchorFrame+elapsedSteps,last);
    if(elapsedSteps>=1&&dueFrame!==frame){timer=setTimeout(()=>tick(epoch),0);return}
    timer=setTimeout(()=>tick(epoch),Math.max(1,(Math.floor(elapsed/interval)+1)*interval-elapsed));
}
function anchorPlayback(afterRender){
    if(!playing)return;
    const epoch=++playbackEpoch;clearTimeout(timer);timer=null;
    playbackAnchorFrame=frame;playbackAnchorTime=performance.now();
    Promise.resolve(afterRender).then(()=>schedulePlayback(epoch),()=>schedulePlayback(epoch));
}
function tick(epoch){
    if(!playing||epoch!==playbackEpoch)return;
    const interval=playbackInterval(),elapsed=performance.now()-playbackAnchorTime;
    const steps=Math.floor(elapsed/interval);
    if(steps<1){schedulePlayback(epoch);return}
    const last=D.manifest.frames-1,raw=playbackAnchorFrame+steps,loop=$('loopReplay').checked;
    const next=loop?raw%(last+1):Math.min(raw,last);
    if(next===frame){if(!loop&&frame>=last)stopPlayback();else schedulePlayback(epoch);return}
    draw(next).then(()=>{if(!playing||epoch!==playbackEpoch)return;if(!loop&&frame>=last)stopPlayback();else schedulePlayback(epoch)},error=>{$('replayDiscovery').textContent=error.message;stopPlayback()});
}
$('speed').onchange=()=>anchorPlayback();
$('play').onclick=()=>{if(playing){stopPlayback();return}if(!D||mode!=='replay'||frame>=D.manifest.frames-1&&!$('loopReplay').checked)return;playing=true;$('play').textContent='❚❚ Pause';anchorPlayback()};
if(PUBLIC_INSPECTOR){
    document.body.classList.add('public-inspector');document.title=PUBLIC_INSPECTOR.title;
    $('replayName').textContent=PUBLIC_INSPECTOR.title;$('selectedPoint').textContent='Click a point to inspect its coordinates.';
    setNavigationTrack('frames');
    loadReplay('public').then(()=>{
        $('replayName').textContent=PUBLIC_INSPECTOR.title;
        $('selectedPoint').textContent='Click a point to inspect its coordinates.';
        $('showReplayPath').disabled=!PUBLIC_INSPECTOR.reference_path;
        $('replayPathStatus').textContent=PUBLIC_INSPECTOR.path_message||'';
        $('replayDiscovery').textContent='';
    }).catch(error=>{$('replayDiscovery').textContent=error.message});
}
</script></body></html>"""

HTML = HTML.replace(
    "/* __REPLAY_MODELS__ */",
    Path(__file__).with_name("replay_models.js").read_text(encoding="utf-8"),
)


def building_geometry(manifest: dict) -> dict | None:
    """Read authored walls/roof omitted from the replay's dynamic obstacles."""
    from swarmecho.core.config import MAP_DIR

    name = Path(str(manifest.get("map_name", ""))).stem
    path = resolve_map_file(MAP_DIR / f"{name}.yaml", MAP_DIR)
    data = manifest.get("building_snapshot")
    source = "replay snapshot" if data is not None else "current map (legacy artifact)"
    if data is None:
        if not path.is_file():
            return None
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data.get("format") != "swarmecho-map/v1":
        return None
    grid = data["building_cell_grid"]
    cols, rows, layers = (grid[key] for key in ("cols", "rows", "layers"))
    cell = data["cell_size_m"]
    wall_half, tile_half = data["wall_thickness_m"] / 2, data["tile_thickness_m"] / 2
    interior = {tuple(c) for c in data.get("interior_cells", [
        [x, y, z] for x in range(cols) for y in range(rows) for z in range(layers)
    ])}
    walls, roofs, floors, solid_min, solid_max = [], [], [], [], []
    special = data["geometry"]
    openings = {axis: {tuple(v) for suffix in ("doors", "windows") for v in special.get(f"{axis}_{suffix}", [])}
                for axis in ("x", "y")}
    for axis, key in ((0, "x_walls"), (1, "y_walls")):
        for x, y, z in data["geometry"][key]:
            if (x, y, z) in openings["xy"[axis]]:
                continue
            lo = [x * cell, y * cell, z * cell]
            hi = [(x + 1) * cell, (y + 1) * cell, (z + 1) * cell]
            lo[axis] -= wall_half
            hi[axis] = lo[axis] + 2 * wall_half
            neighbor = [x, y, z]
            neighbor[axis] -= 1
            walls.append({"lo": lo, "hi": hi, "storey": z,
                          "outer": (x, y, z) not in interior or tuple(neighbor) not in interior})
            if (x, y)[axis] not in (0, (cols, rows)[axis]):
                solid_min.append(lo)
                solid_max.append(hi)
    for x, y, z in data["geometry"]["tiles"]:
        if z not in (0, layers):
            solid_min.append([x * cell, y * cell, z * cell - tile_half])
            solid_max.append([(x + 1) * cell, (y + 1) * cell, z * cell + tile_half])
        if (x, y, z) in interior:
            floors.append({"lo": [x * cell, y * cell, z * cell - tile_half],
                           "hi": [(x + 1) * cell, (y + 1) * cell, z * cell + tile_half],
                           "storey": z})
        if (x, y, z - 1) in interior and (x, y, z) not in interior:
            roofs.append({"lo": [x * cell, y * cell, z * cell - tile_half],
                          "hi": [(x + 1) * cell, (y + 1) * cell, z * cell + tile_half],
                          "storey": z - 1})
    if any(openings.values()) or special.get("stairs"):
        from swarmecho.env.buildings import compile_building
        compiled = compile_building({**data, "width": cols * cell, "height": rows * cell, "depth": layers * cell})
        box_key = lambda lo, hi: tuple(np.round(np.r_[lo, hi], 4))
        existing = {box_key(lo, hi) for lo, hi in zip(solid_min, solid_max)}
        for lo, hi in zip(compiled.solid_min_m.tolist(), compiled.solid_max_m.tolist()):
            if box_key(lo, hi) not in existing:
                walls.append({"lo": lo, "hi": hi, "storey": max(0, int(lo[2] / cell)), "outer": False})
        solid_min, solid_max = compiled.solid_min_m.tolist(), compiled.solid_max_m.tolist()
    return {"layers": layers, "cell_size_m": cell, "walls": walls, "roofs": roofs, "floors": floors,
            "source": source,
            "solid_min": data.get("solid_min_m", solid_min),
            "solid_max": data.get("solid_max_m", solid_max)}


def replay_payload(manifest_path: str | Path) -> dict:
    manifest, arrays = load_replay(manifest_path)
    payload = {
        "kind": "replay",
        "manifest": manifest,
        "building": building_geometry(manifest),
        **{name: value.tolist() for name, value in arrays.items()},
    }
    payload["configuration"] = artifact_configuration(Path(manifest_path).resolve(), payload)
    return payload


def heatmap_payload(info_path: str | Path) -> dict:
    """Load an evaluation CSV and its optional inspector metadata sidecar."""
    path = Path(info_path)
    records = load_eval_info_csv(path)
    if records["positions"].shape[-1] != 3:
        raise ValueError(f"heatmaps require x,y,z coordinates: {path}")
    manifest = {
        "format": "swarmecho-eval-heatmap/v1",
        "data_file": path.name,
        "map_name": path.stem,
    }
    sidecar = path.with_suffix(".heatmap.json")
    if sidecar.exists():
        try:
            manifest.update(json.loads(sidecar.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            pass
    manifest["format"] = canonical_marker(manifest["format"])
    checkpoint = _nearest_heatmap_checkpoint(path, manifest)
    if checkpoint is not None:
        manifest["checkpoint"] = str(checkpoint)
    obstacle_min = records["obstacle_min"]
    obstacle_max = records["obstacle_max"]
    layout_file = manifest.get("layout_file")
    if layout_file:
        from swarmecho.training.artifacts import load_eval_layout
        lower, upper = load_eval_layout(path.parent / layout_file)
        obstacle_min = np.broadcast_to(lower, (len(records["positions"]), *lower.shape))
        obstacle_max = np.broadcast_to(upper, (len(records["positions"]), *upper.shape))
    payload = {
        "kind": "heatmap",
        "manifest": manifest,
        "building": building_geometry(manifest),
        "positions": records["positions"].tolist(),
        **({"base_positions": records["base_positions"].tolist()} if "base_positions" in records else {}),
        "stages": records["stages"].tolist(),
        "stage_rates": {
            "chain_success": records["chain_success_rate"].tolist(),
            "found_and_delivered": records[
                "found_and_delivered_rate"
            ].tolist(),
            "visually_found": records["visually_found_rate"].tolist(),
        },
        "distance_to_base": records["distance_to_base"].tolist(),
        "final_chain_length": records["final_chain_length"].tolist(),
        "obstacle_min": obstacle_min.tolist(),
        "obstacle_max": obstacle_max.tolist(),
    }
    payload["configuration"] = artifact_configuration(path.resolve(), payload)
    return payload


def _nearest_heatmap_checkpoint(info_path: Path, manifest: dict) -> Path | None:
    """Resolve a heatmap to its closest saved checkpoint in the same run."""
    configured = manifest.get("checkpoint")
    if configured:
        from swarmecho.core.paths import resolve_project_path
        configured_path = resolve_project_path(configured)
        if configured_path.is_dir():
            return configured_path

    artifacts_dir = next(
        (parent for parent in info_path.parents if parent.name == "artifacts"),
        None,
    )
    training_update = manifest.get("training_update")
    if artifacts_dir is None or training_update is None:
        return None

    checkpoints_dir = artifacts_dir.parent / "checkpoints"
    candidates = [
        path
        for path in checkpoints_dir.iterdir()
        if path.is_dir() and parse_checkpoint_update(path) is not None
    ] if checkpoints_dir.is_dir() else []
    if not candidates:
        return None
    target_update = int(training_update)
    return min(
        candidates,
        key=lambda path: abs(parse_checkpoint_update(path) - target_update),
    )


def inspector_html() -> str:
    """Embed the installed Plotly runtime so inspection also works offline."""
    from plotly.offline import get_plotlyjs

    external = '<script src="https://cdn.plot.ly/plotly-3.0.1.min.js"></script>'
    return HTML.replace(external, f"<script>{get_plotlyjs()}</script>")


_DISCOVERY_METADATA = ContextVar("inspector_discovery_metadata", default=None)


@contextmanager
def _discovery_metadata_snapshot():
    """Check each metadata file's timestamp once per HTTP request."""
    token = _DISCOVERY_METADATA.set({})
    try:
        yield
    finally:
        _DISCOVERY_METADATA.reset(token)


@lru_cache(maxsize=4096)
def _inspector_metadata_at_stamp(path: Path, modified_ns: int, size: int) -> dict | None:
    """Cache the small subset of metadata needed by the artifact picker."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    keys = ("format", "data_file", "robustness_runs", "environment_steps",
            "target_selection", "artifact_scope", "eval_name",
            "random_eval_map_id", "random_eval_group", "map_suite_map_id",
            "map_suite_group", "source_map_name", "map_name", "required_agents")
    return {key: data[key] for key in keys if key in data}


def _inspector_metadata(path: Path) -> dict | None:
    """Reuse JSON metadata until its file timestamp or size changes."""
    snapshot = _DISCOVERY_METADATA.get()
    if snapshot is not None and path in snapshot:
        return snapshot[path]
    try:
        stamp = path.stat()
        metadata = _inspector_metadata_at_stamp(path, stamp.st_mtime_ns, stamp.st_size)
    except OSError:
        metadata = None
    if snapshot is not None:
        snapshot[path] = metadata
    return metadata


def map_suite_metadata(kind, path):
    sidecar = path.with_suffix(".heatmap.json") if kind == "heatmap" else path
    data = _inspector_metadata(sidecar) or {}
    return {key: data[key] for key in ("random_eval_map_id", "random_eval_group",
                                       "map_suite_map_id", "map_suite_group", "source_map_name",
                                        "map_name", "eval_name", "required_agents",
                                        "target_selection") if key in data}


_REPLAY_STEPS = re.compile(r"(?:^|_)s0*(\d+)([Mk])(?:$|[._])", re.IGNORECASE)


def _replay_steps_label(manifest_path: Path) -> str | None:
    """Return the compact, unpadded step suffix for a replay."""
    match = _REPLAY_STEPS.search(manifest_path.stem)
    if match:
        return f"{int(match.group(1))}{match.group(2)}"
    metadata_path = (manifest_path.with_suffix(".heatmap.json")
                     if manifest_path.suffix == ".csv" else manifest_path)
    metadata = _inspector_metadata(metadata_path) or {}
    steps = metadata.get("environment_steps")
    if steps is None:
        return None
    steps = int(steps)
    if steps >= 1_000_000:
        return f"{round(steps / 1_000_000):g}M"
    if steps >= 1_000:
        return f"{round(steps / 1_000):g}k"
    return str(steps)


def replay_label(manifest_path: str | Path) -> str:
    """Return the run name and compact training steps for the replay picker."""
    path = Path(manifest_path)
    run_name = _artifact_run_name(path, fallback=path.stem)
    kind = "Target-Replay" if _is_target_replay(path) else "Replay"
    return _artifact_label(
        run_name,
        _replay_steps_label(path),
        kind,
        eval_name=_artifact_eval_name(path),
    )


def _is_target_replay(manifest_path: str | Path) -> bool:
    """Identify both legacy and coordinate-qualified manual target replays."""
    path = Path(manifest_path)
    metadata = _inspector_metadata(path) or {}
    if metadata.get("target_selection") in {"TARGET", "TARGET-REPLAY"}:
        return True
    return bool(re.search(r"(?:^|_)TARGET(?:-REPLAY)?(?:_|$)", path.stem))


def heatmap_label(info_path: str | Path) -> str:
    """Return a compact heatmap label that exposes train/eval provenance."""
    path = Path(info_path)
    run_name = _artifact_run_name(path, fallback=path.stem)
    scope = _heatmap_scope(path)
    return _artifact_label(
        run_name,
        _replay_steps_label(path),
        f"{scope.upper()} Heatmap",
        eval_name=_artifact_eval_name(path.with_suffix(".heatmap.json")),
    )


def _heatmap_scope(info_path: Path) -> str:
    """Read artifact scope, falling back to the canonical folder layout."""
    sidecar = info_path.with_suffix(".heatmap.json")
    scope = (_inspector_metadata(sidecar) or {}).get("artifact_scope")
    if scope in {"train", "eval"}:
        return scope

    parts = info_path.parts
    try:
        scope = parts[parts.index("artifacts") + 1]
        if scope in {"train", "eval"}:
            return scope
    except (ValueError, IndexError):
        pass
    return "eval"


def _artifact_run_name(path: Path, *, fallback: str) -> str:
    parts = path.parts
    try:
        return inspector_run_name(Path(*parts[:parts.index("artifacts")]))
    except ValueError:
        return inspector_run_name(path.parent.parent) if path.parent.name == "replays" else fallback


def _artifact_eval_name(path: Path) -> str | None:
    """Read the optional human evaluation label without exposing timestamps."""
    value = (_inspector_metadata(path) or {}).get("eval_name")
    return value if isinstance(value, str) and value else None


def _artifact_label(
    run_name: str,
    steps: str | None,
    kind: str,
    *,
    eval_name: str | None = None,
) -> str:
    label = f"{run_name}_[{steps or 'unknown'}]_[{kind}]"
    return f"{label}_[{eval_name}]" if eval_name else label


def discover_checkpoint_sources(checkpoint: Path) -> list[tuple[str, Path]]:
    """Find completed eval artifacts in the checkpoint's fixed folder layout."""
    sources: set[tuple[str, Path]] = set()
    for evaluation in (checkpoint, *checkpoint.glob("eval_*")):
        if not evaluation.resolve().is_relative_to(checkpoint):
            continue
        replay_dir = evaluation / "replays"
        if replay_dir.resolve().is_relative_to(checkpoint):
            for path in replay_dir.glob("*.json"):
                path = path.resolve()
                if not path.is_relative_to(checkpoint):
                    continue
                metadata = _inspector_metadata(path) or {}
                data_file = metadata.get("data_file")
                if metadata.get("format") != "swarmecho-replay/v1" or not isinstance(data_file, str):
                    continue
                data_path = (path.parent / data_file).resolve()
                if data_path.is_relative_to(checkpoint) and data_path.is_file():
                    sources.add(("replay", path))

        data_dir = evaluation / "data"
        if data_dir.resolve().is_relative_to(checkpoint):
            for path in data_dir.glob("eval_info_*.csv"):
                path = path.resolve()
                sidecar = path.with_suffix(".heatmap.json")
                if not (path.is_relative_to(checkpoint) and sidecar.resolve().is_relative_to(checkpoint)):
                    continue
                try:
                    metadata = _inspector_metadata(sidecar)
                    if metadata is None or int(metadata.get("robustness_runs", 1)) < 1:
                        continue
                    with path.open(newline="") as csv_file:
                        fields = set(next(csv.reader(csv_file), []))
                    rates = {"chain_success_rate", "found_and_delivered_rate", "visually_found_rate"}
                    if ({"x", "y", "z", "distance_to_base"}.issubset(fields)
                            and ("stage" in fields or rates.issubset(fields))):
                        sources.add(("heatmap", path))
                except (OSError, ValueError, TypeError, csv.Error):
                    continue
    return sorted(sources, key=lambda source: (source[1].stat().st_mtime_ns, source[1]), reverse=True)


def default_outputs_root() -> Path:
    project_outputs = Path(__file__).resolve().parents[3] / "outputs"
    return (project_outputs if project_outputs.is_dir() else Path.cwd() / "outputs").resolve()


def path_under_outputs(value: str, outputs_root: Path) -> Path:
    path = Path(value.replace("\\", "/"))
    return outputs_root / (Path(*path.parts[1:]) if path.parts[:1] == ("outputs",) else path)


def checkpoint_relative_path(checkpoint: Path, outputs_root: Path) -> Path | None:
    if checkpoint.is_relative_to(outputs_root):
        relative = checkpoint.relative_to(outputs_root)
        if len(relative.parts) == 4 and relative.parts[1:3] == ("artifacts", "eval"):
            return relative
    return None


def resolve_url_checkpoint(value: str, outputs_root: Path, default: Path) -> Path:
    """Resolve a URL selection without listing the outputs directory."""
    candidate = path_under_outputs(value, outputs_root).resolve()
    if candidate == default:
        return default
    if checkpoint_relative_path(candidate, outputs_root) is not None and candidate.is_dir():
        return candidate
    raise ValueError("Choose a checkpoint evaluation folder under outputs.")


def make_handler(default: Path, outputs_root: Path):
    default, outputs_root = default.resolve(), outputs_root.resolve()
    sizes_file = model_sizes_path()
    encoded_html = inspector_html().encode()
    cached_sources: dict[Path, list[tuple[str, Path]]] = {}
    manifests_lock = threading.Lock()
    path_executor = ProcessPoolExecutor(max_workers=1)
    path_jobs: dict[tuple[Path, str], Future] = {}
    path_jobs_lock = threading.Lock()
    export_jobs: dict[str, tuple[Path, Future]] = {}
    export_jobs_lock = threading.Lock()

    def request_checkpoint(query: dict[str, list[str]]) -> Path:
        selected = query.get("checkpoint")
        return resolve_url_checkpoint(selected[0], outputs_root, default) if selected else default

    def source_id(kind: str, path: Path) -> str:
        return hashlib.sha256(f"{kind}:{path}".encode()).hexdigest()

    def available_sources(checkpoint: Path, *, refresh: bool = False) -> list[tuple[str, Path]]:
        with manifests_lock:
            if not refresh and checkpoint in cached_sources:
                return cached_sources[checkpoint]
        sources = discover_checkpoint_sources(checkpoint)
        with manifests_lock:
            cached_sources[checkpoint] = sources
        return sources

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, result: object, status: int = 200):
            body = json.dumps(result).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path not in {"/api/export", "/api/model-sizes"}:
                self.send_error(404)
                return
            # Writes to the local inspector use same-origin JSON requests.
            origin = self.headers.get("Origin")
            if ((origin and urllib.parse.urlparse(origin).netloc != self.headers.get("Host"))
                    or self.headers.get("Sec-Fetch-Site") == "cross-site"
                    or self.headers.get("Content-Type", "").split(";")[0] != "application/json"):
                self.send_json({"message": "This action requires a same-origin JSON request."}, 403)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                limit = 1024 if parsed.path == "/api/model-sizes" else 2 * 1024 * 1024
                if not 0 < length <= limit:
                    raise ValueError("Invalid JSON request size.")
                request = json.loads(self.rfile.read(length))
                if parsed.path == "/api/model-sizes":
                    try:
                        sizes = save_model_sizes(sizes_file, request)
                    except OSError as exc:
                        self.send_json({"message": f"Could not save model sizes: {exc}"}, 500)
                        return
                    self.send_json(sizes)
                    return
                checkpoint = request_checkpoint(urllib.parse.parse_qs(parsed.query, keep_blank_values=True))
                if not isinstance(request, dict):
                    raise ValueError("Invalid export request.")
                from swarmecho.visualize.public_export import (
                    export_public_artifact, validate_page_name, validate_gallery_metadata, thumbnail_bytes,
                )
                name = validate_page_name(request.get("slug"))
                section, tags = validate_gallery_metadata(request.get("section", "General"), request.get("tags", []))
                thumbnail_bytes(request.get("thumbnail"))
                title = request.get("title", "")
                if not isinstance(title, str) or len(title) > 160:
                    raise ValueError("Page title must be at most 160 characters.")
                for option in ("reference_path", "overwrite"):
                    if not isinstance(request.get(option, False), bool):
                        raise ValueError(f"{option} must be a boolean.")
                source = next((source for source in available_sources(checkpoint)
                               if source_id(*source) == request.get("id")), None)
                if source is None:
                    raise ValueError("Select an available replay or heatmap first.")
                with export_jobs_lock:
                    if any(not job.done() for _, job in export_jobs.values()):
                        self.send_json({"message": "An export is already running. Wait for it to finish."}, 409)
                        return
                    while len(export_jobs) >= 20:
                        export_jobs.pop(next(iter(export_jobs)))
                    identifier = secrets.token_urlsafe(24)
                    job = path_executor.submit(
                        export_public_artifact, str(source[1]), name=name, title=title,
                        reference_path=request.get("reference_path", False),
                        overwrite=request.get("overwrite", False),
                        section=section, tags=tags, thumbnail=request.get("thumbnail"),
                    )
                    export_jobs[identifier] = (checkpoint, job)
                self.send_json({"id": identifier, "status": "pending"}, 202)
            except (ValueError, TypeError, OSError, RuntimeError) as exc:
                self.send_json({"message": str(exc)}, 400)

        @_discovery_metadata_snapshot()
        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/api/model-sizes":
                try:
                    self.send_json(read_model_sizes(sizes_file))
                except (ValueError, OSError) as exc:
                    self.send_json({"message": f"Could not read saved model sizes: {exc}"}, 500)
                return
            query = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
            if parsed.path in {"/", "/index.html", "/api/replays", "/api/replay", "/api/replay-path", "/api/export"}:
                try:
                    checkpoint = request_checkpoint(query)
                except (OSError, ValueError, RuntimeError):
                    self.send_error(404, "Checkpoint evaluation folder not found")
                    return
            if parsed.path == "/api/export-sections":
                from swarmecho.visualize.public_export import public_sections
                try:
                    self.send_json(public_sections())
                except (ValueError, OSError, KeyError) as exc:
                    self.send_json({"message": str(exc)}, 400)
                return
            elif parsed.path == "/api/export":
                identifier = query.get("id", [""])[0]
                with export_jobs_lock:
                    entry = export_jobs.get(identifier)
                if entry is None or entry[0] != checkpoint:
                    self.send_json({"message": "Export job not found."}, 404)
                    return
                _, job = entry
                if not job.done():
                    self.send_json({"status": "pending"})
                else:
                    try:
                        self.send_json({"status": "ready", **job.result()})
                    except Exception as exc:
                        self.send_json({"status": "error", "message": str(exc)})
                return
            elif parsed.path.startswith("/public-inspector/"):
                from swarmecho.visualize.public_export import default_public_root
                public_root = default_public_root().resolve()
                asset = (public_root / urllib.parse.unquote(parsed.path[len("/public-inspector/"):])).resolve()
                if not asset.is_relative_to(public_root):
                    self.send_error(404)
                    return
                if asset.is_dir():
                    if not parsed.path.endswith("/"):
                        self.send_response(302)
                        self.send_header("Location", parsed.path + "/")
                        self.end_headers()
                        return
                    asset = (asset / "index.html").resolve()
                    if not asset.is_relative_to(public_root):
                        self.send_error(404)
                        return
                if not asset.is_file() or asset.suffix not in {".html", ".json", ".js", ".gz", ".png"}:
                    self.send_error(404)
                    return
                body = asset.read_bytes()
                # Gzip files are chunks of one stream, decoded by the browser
                # viewer rather than by automatic HTTP content decoding.
                content_type = "application/octet-stream" if asset.suffix == ".gz" else (
                    mimetypes.guess_type(str(asset))[0] or "application/octet-stream"
                )
            elif parsed.path == "/api/replays":
                try:
                    sources = available_sources(checkpoint, refresh=True)
                    run_id = hashlib.sha256(str(checkpoint).encode()).hexdigest()
                    items = [
                        {
                            "id": source_id(kind, path),
                            "run_id": run_id,
                            "kind": kind,
                            "modified": path.stat().st_mtime,
                            **map_suite_metadata(kind, path),
                            "label": replay_label(path) if kind == "replay" else heatmap_label(path),
                            "selected": index == 0,
                        }
                        for index, (kind, path) in enumerate(sources)
                    ]
                except (OSError, ValueError, RuntimeError):
                    self.send_error(404, "Checkpoint evaluations could not be loaded")
                    return
                body, content_type = json.dumps(items).encode(), "application/json"
            elif parsed.path == "/api/replay-path":
                identifier = query.get("id", [""])[0]
                try:
                    source = next((path for kind, path in available_sources(checkpoint)
                                   if kind == "replay" and source_id(kind, path) == identifier), None)
                    if source is None:
                        self.send_error(404, "Replay not found")
                        return
                    stamp = source_stamp(source)
                    route = cached_route(source, stamp)
                    if route is not None:
                        result = {"status": "ready", "route": route}
                    else:
                        key = (source, json.dumps(stamp, sort_keys=True))
                        with path_jobs_lock:
                            job = path_jobs.get(key)
                            if job is None:
                                job = path_executor.submit(compute_and_cache, str(source), stamp)
                                path_jobs[key] = job
                        if job.done():
                            try:
                                result = {"status": "ready", "route": job.result()}
                            except Exception as exc:
                                result = {"status": "error", "message": str(exc)}
                        else:
                            result = {"status": "pending"}
                except (OSError, ValueError, KeyError) as exc:
                    result = {"status": "error", "message": str(exc)}
                body, content_type = json.dumps(result).encode(), "application/json"
            elif parsed.path == "/api/replay":
                try:
                    identifier = query.get("id", [""])[0]
                    source = next((source for source in available_sources(checkpoint)
                                   if source_id(*source) == identifier), None)
                    if source is None:
                        raise ValueError("Unknown artifact")
                    kind, path = source
                    payload = replay_payload(path) if kind == "replay" else heatmap_payload(path)
                    body = json.dumps(payload).encode()
                except (IndexError, ValueError, OSError):
                    self.send_error(404, "Replay not found")
                    return
                content_type = "application/json"
            elif parsed.path in {"/", "/index.html"}:
                body, content_type = encoded_html, "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            if parsed.path.startswith("/public-inspector/"):
                self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            return

    return Handler


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Inspect one checkpoint's completed evaluations.")
    parser.add_argument("--checkpoint", required=True, metavar="FOLDER",
                        help="Evaluation checkpoint folder, relative to the current directory or outputs")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--no-open", action="store_true", help="Print the URL without opening a browser")
    args = parser.parse_args(argv)

    outputs_root = default_outputs_root()
    checkpoint = Path(args.checkpoint.replace("\\", "/"))
    if not checkpoint.is_dir() and not checkpoint.is_absolute():
        checkpoint = path_under_outputs(args.checkpoint, outputs_root)
    if not checkpoint.is_dir():
        parser.error(f"Checkpoint evaluation folder does not exist: {checkpoint}")
    checkpoint = checkpoint.resolve()
    selection = checkpoint_relative_path(checkpoint, outputs_root) or checkpoint

    with ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(checkpoint, outputs_root)) as server:
        query = urllib.parse.urlencode({"checkpoint": selection.as_posix()}, safe="/:")
        url = f"http://127.0.0.1:{server.server_port}/?{query}"
        print(f"SwarmEcho Thesis Inspector: {url}", flush=True)
        print(f"Checkpoint evaluations: {checkpoint}", flush=True)
        if not args.no_open:
            threading.Timer(0.3, webbrowser.open, args=(url,)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()


