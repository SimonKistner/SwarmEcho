// Dimensions are fractions of the symbol width in the replay's Z-up world.
// The four rotor positions and the two antenna arcs follow robotics-v1.tex.
const replayTargetPalettes = {
    Green: [[36,139,117], [34,199,129], [66,245,111], [163,255,48]],
    // Figure Lab's terracotta and the original inspector's informed red anchor this range.
    Warm: [[165,75,56], [207,89,68], [251,113,133], [255,128,68], [255,173,65]]
};
let replayTargetAccent = '#fb7185';
const replayChainColor = '#41f46f';

function initializeTargetPalettes() {
    for (const [family, stops] of Object.entries(replayTargetPalettes)) {
        const radio = $('targetPalette' + family), slider = $('target' + family);
        const gradient = stops.map(rgb => 'rgb(' + rgb.join(',') + ')').join(',');
        slider.style.setProperty('--palette-ramp', 'linear-gradient(to right,' + gradient + ')');
        function update() {
            const fraction = Number(slider.value) / 100 * (stops.length - 1);
            const index = Math.min(Math.floor(fraction), stops.length - 2);
            const rgb = stops[index].map((start, channel) =>
                Math.round(start + (stops[index + 1][channel] - start) * (fraction - index)));
            const color = '#' + rgb.map(c => c.toString(16).padStart(2, '0')).join('');
            $('target' + family + 'Value').textContent = color.toUpperCase();
            slider.style.setProperty('--palette-color', color);
            slider.setAttribute('aria-valuetext', color.toUpperCase());
            if (radio.checked) {
                replayTargetAccent = color;
                document.documentElement.style.setProperty('--replay-target-accent', color);
                replayModelSurfaces.clear();
                redrawReplayAppearance();
            }
        }
        radio.onchange = update;
        slider.oninput = () => { radio.checked = true; update(); };
        update();
    }
}
const replayActorBlue = '#60a5fa';
const replayArcCenterHeight = .695;
const replayModelTemplates = (() => {
    const ink = '#263A4D';
    const shadow = '#465D70';
    const silver = '#A9BEC9';
    const porcelain = '#EDF3F4';
    const accent = 'accent';
    const tau = 2 * Math.PI;

    function builder() {
        const vertices = [], faces = [], colors = [];
        function vertex(point) {
            vertices.push(point);
            return vertices.length - 1;
        }
        function face(a, b, c, color) {
            faces.push([a, b, c]);
            colors.push(color);
        }
        function band(lower, upper, color) {
            for (let j = 0; j < lower.length; j++) {
                const next = (j + 1) % lower.length;
                face(lower[j], lower[next], upper[next], color);
                face(lower[j], upper[next], upper[j], color);
            }
        }
        function cap(ring, color) {
            for (let j = 1; j < ring.length - 1; j++) {
                face(ring[0], ring[j], ring[j + 1], color);
            }
        }
        function loft(levels, walls, top, bottom = ink) {
            const rings = levels.map(points => points.map(vertex));
            for (let j = 1; j < rings.length; j++) band(rings[j - 1], rings[j], walls[j - 1]);
            cap(rings[0].slice().reverse(), bottom);
            cap(rings[rings.length - 1], top);
        }
        function beam(start, end, radius, color) {
            const [dx, dy, dz] = end.map((value, i) => value - start[i]);
            const length = Math.hypot(dx, dy, dz);
            const horizontal = Math.hypot(dx, dy);
            const u = horizontal ? [-dy / horizontal, dx / horizontal, 0] : [1, 0, 0];
            const v = [-dz * u[1] / length, dz * u[0] / length, (dx * u[1] - dy * u[0]) / length];
            const levels = [start, end].map(point =>
                Array.from({length: 6}, (_, i) => point.map((value, axis) =>
                    value + radius * (u[axis] * Math.cos(tau * i / 6) + v[axis] * Math.sin(tau * i / 6)))));
            loft(levels, [color], color, color);
        }
        return {vertices, faces, colors, vertex, face, band, cap, loft, beam};
    }

    function circle(x, y, z, radius, segments) {
        return Array.from({length: segments}, (_, i) => [
            x + radius * Math.cos(tau * i / segments),
            y + radius * Math.sin(tau * i / segments),
            z
        ]);
    }

    function rotor(mesh, x, y, phase) {
        // A hollow duct with a bright beveled lip silhouettes the propeller.
        const profile = [
            [.154, -.005], [.167, .008], [.167, .034],
            [.157, .046], [.132, .046], [.126, .036], [.126, -.005]
        ];
        const rings = profile.map(([radius, z]) => circle(x, y, z, radius, 16).map(mesh.vertex));
        const finishes = [shadow, ink, silver, porcelain, silver, shadow, ink];
        rings.forEach((ring, i) => mesh.band(ring, rings[(i + 1) % rings.length], finishes[i]));

        for (const angle of [phase, phase + Math.PI]) {
            const blade = [[.009, -.012], [.095, -.026], [.120, -.012], [.103, .009], [.022, .021]];
            const levels = [.006, .018].map(z => blade.map(([a, b]) => [
                x + a * Math.cos(angle) - b * Math.sin(angle),
                y + a * Math.sin(angle) + b * Math.cos(angle), z
            ]));
            mesh.loft(levels, [ink], silver);
        }
        mesh.loft([
            circle(x, y, -.022, .032, 8),
            circle(x, y, .023, .033, 8),
            circle(x, y, .034, .024, 8)
        ], [ink, shadow], accent);
    }

    function drone() {
        const mesh = builder();
        const hull = [[-.25,-.085],[-.20,-.146],[.13,-.146],[.246,-.084],
                      [.246,.084],[.13,.146],[-.20,.146],[-.25,.085]];
        const hullLevel = (scale, z) => hull.map(([x, y]) => [x * scale, y * scale, z]);
        mesh.loft([hullLevel(.80,-.108), hullLevel(1,-.068), hullLevel(1,.018), hullLevel(.82,.081)],
            [shadow, ink, silver], porcelain);

        // Inset service cover and a narrow nose stripe give the body direction.
        const cover = hull.map(([x,y]) => [x * .66 - .020, y * .69, .082]);
        mesh.loft([cover, cover.map(([x,y]) => [x * .95, y * .94, .102])], [shadow], accent);
        const nose = [[.124,-.069,.082],[.148,-.055,.082],[.148,.055,.082],[.124,.069,.082]];
        mesh.cap(nose.map(mesh.vertex), ink);

        for (const forward of [-1,1]) {
            for (const side of [-1,1]) {
                const x = .304 * forward, y = .333 * side;
                mesh.beam([.11 * forward,.075 * side,-.043], [x,y,-.021], .033, shadow);
                rotor(mesh, x, y, forward * side * .56 + side * .25);
            }
        }
        return mesh;
    }

    function silhouetteDrone() {
        const mesh = builder();
        const body = [[-.29,-.12],[-.18,-.21],[.16,-.21],[.30,-.10],
                      [.30,.10],[.16,.21],[-.18,.21],[-.29,.12]];
        const bodyRing = (scale, z) => body.map(([x,y]) => [x * scale,y * scale,z]);
        // A broad colored hull and four solid rotor discs stay distinct at replay scale.
        mesh.loft([bodyRing(.84,-.14),bodyRing(1,-.07),bodyRing(1,.08),bodyRing(.9,.13)],
            [ink,accent,accent],accent,accent);
        for (const forward of [-1,1]) {
            for (const side of [-1,1]) {
                const x = .32*forward, y = .32*side;
                mesh.beam([.13*forward,.09*side,-.04],[x,y,-.02],.055,porcelain);
                mesh.loft([circle(x,y,-.055,.15,12),circle(x,y,.012,.18,12),
                           circle(x,y,.054,.16,12)], [ink,porcelain],porcelain,porcelain);
            }
        }
        return mesh;
    }

    function antennaArc(mesh, side, radius, thickness, centerHeight, color) {
        // A curved tube in the mast's XZ plane, open at both ends.
        const rings = [];
        for (let j = 0; j <= 12; j++) {
            const theta = -Math.PI / 4 + j * Math.PI / 24;
            const ring = [];
            for (let k = 0; k < 8; k++) {
                const phi = tau * k / 8;
                const radial = radius + thickness * Math.cos(phi);
                ring.push(mesh.vertex([side * radial * Math.cos(theta), side * thickness * Math.sin(phi),
                    centerHeight + radial * Math.sin(theta)]));
            }
            if (j) mesh.band(rings[j-1], ring, color);
            rings.push(ring);
        }
        mesh.cap(rings[0].slice().reverse(), color);
        mesh.cap(rings[rings.length-1], color);
    }

    function base() {
        const mesh = builder();
        const footprint = [[-1,-1],[1,-1],[1,1],[-1,1]];
        const square = (width,z) => footprint.map(([x,y]) => [x * width,y * width,z]);
        mesh.loft([square(.282,0),square(.282,.034),square(.26,.060)], [ink,silver], shadow);
        // The lower panels carry the knowledge state, even in a distant view.
        mesh.loft([square(.248,.058),square(.179,.22),square(.172,.238),square(.036,.556)],
            [accent,shadow,porcelain], silver);

        // Dark corner ribs and an uninterrupted horizontal belt carry the
        // triangular mast and crossbar from the drawing into three dimensions.
        for (const [x,y] of footprint) {
            mesh.beam([.249*x,.249*y,.060],[.035*x,.035*y,.557],.013,shadow);
        }
        mesh.beam([0,0,.553],[0,0,.674],.022,ink);
        const tip = [[.022,.649],[.052,.670],[.058,.700],[.048,.727],[.021,.746]];
        mesh.loft(tip.map(([r,z]) => circle(0,0,z,r,12)), [shadow,accent,accent,silver],porcelain);
        mesh.firstArcVertex = mesh.vertices.length;
        for (const side of [-1,1]) {
            antennaArc(mesh, side, .279, .018, replayArcCenterHeight, accent);
            antennaArc(mesh, side, .467, .034, replayArcCenterHeight, accent);
        }
        return mesh;
    }
    function target() {
        const mesh = builder();
        const paleGreen = '#EDF7F2';
        function outline(radius, arm, height) {
            return [[-arm,-radius],[arm,-radius],[arm,-arm],[radius,-arm],
                    [radius,arm],[arm,arm],[arm,radius],[-arm,radius],
                    [-arm,arm],[-radius,arm],[-radius,-arm],[-arm,-arm]]
                .map(([x,y]) => mesh.vertex([x,y,height]));
        }
        const bottom = outline(.5,.17,-.08);
        const top = outline(.5,.17,.08);
        mesh.band(bottom,top,accent);
        for (const [outer, height] of [[bottom,-.08],[top,.08]]) {
            const inner = outline(.465,.135,height);
            const reverse = height < 0;
            mesh.band(reverse ? inner : outer, reverse ? outer : inner, accent);
            // Five coplanar rectangles cover the cross without a radial triangle fan.
            for (const corners of [[0,1,2,11],[11,2,5,8],[2,3,4,5],[8,5,6,7],[10,11,8,9]]) {
                const indices = corners.map(i => inner[i]);
                mesh.cap(reverse ? indices.reverse() : indices, paleGreen);
            }
        }
        return mesh;
    }
    return {drone:drone(), silhouette:silhouetteDrone(), base:base(), target:target()};
})();

function replayModelWidth(world) {
    return Math.max(world[0], world[1]) * .045;
}

// Make a single axis box for the entire replay, including both drone styles and
// all camera-facing / spinning orientations at the maximum slider settings.
function replaySceneBounds(replay, world) {
    const nominal = replayModelWidth(world);
    const maxWidth = kind => nominal * Number($(kind + 'Scale').max);
    const drone = [...replayModelTemplates.drone.vertices, ...replayModelTemplates.silhouette.vertices];
    const dronePad = [0,1,2].map(k => maxWidth('drone') * Math.max(...drone.map(v => Math.abs(v[k]))));
    const base = replayModelTemplates.base;
    const arcRadius = maxWidth('base') * Math.max(...base.vertices.slice(base.firstArcVertex)
        .map(([x,y,z]) => Math.hypot(x,y,z-replayArcCenterHeight)));
    const targetRadius = maxWidth('target') * Math.max(...replayModelTemplates.target.vertices.map(v => Math.hypot(...v)));
    const ranges = world.map((length,axis) => [-dronePad[axis], length + dronePad[axis]]);
    function include(point, below, above = below) {
        if (!Array.isArray(point) || point.length !== 3 || !point.every(Number.isFinite)) return;
        for (let k = 0; k < 3; k++) {
            ranges[k][0] = Math.min(ranges[k][0], point[k] - below[k]);
            ranges[k][1] = Math.max(ranges[k][1], point[k] + above[k]);
        }
    }
    const zero = [0,0,0], baseBelow = [arcRadius,arcRadius,0];
    const baseAbove = [arcRadius,arcRadius,Math.max(1.14 * maxWidth('base'), replayArcCenterHeight * maxWidth('base') + arcRadius)];
    const targetBelow = [targetRadius,targetRadius,targetRadius];
    const targetAbove = [targetRadius,targetRadius,Math.max(targetRadius,.62 * maxWidth('target'))];
    for (let f = 0; f < replay.position.length; f++) {
        replay.position[f].forEach((point,i) => { if (replay.active[f][i]) include(point,dronePad); });
        include(replay.base_position?.[f],baseBelow,baseAbove);
        if (!replay.target_present || replay.target_present[f]) include(replay.target_position?.[f],targetBelow,targetAbove);
        for (const point of replay.obstacle_min?.[f] || []) include(point,zero);
        for (const point of replay.obstacle_max?.[f] || []) include(point,zero);
    }
    for (const layer of ['walls','floors','roofs']) {
        for (const piece of replay.building?.[layer] || []) { include(piece.lo,zero); include(piece.hi,zero); }
    }
    const spans = ranges.map(([lo,hi]) => hi-lo), mean = Math.cbrt(spans[0] * spans[1] * spans[2]);
    return {ranges, aspectratio:{x:spans[0]/mean, y:spans[1]/mean, z:spans[2]/mean}};
}

// World-space units are isotropic along all three replay axes.
// eye, center, and up use the same coordinates as Plotly scene.camera.
function replayCameraBasis(camera = {}) {
    function components(point) {
        return [point.x, point.y, point.z];
    }
    function cross([a,b,c], [x,y,z]) {
        return [b*z-c*y, c*x-a*z, a*y-b*x];
    }
    function unit(vector, fallback) {
        const norm = Math.hypot(...vector);
        return norm > 1e-8 ? vector.map(value => value / norm) : fallback;
    }
    const eye = components(camera.eye || {x:0,y:-1,z:0});
    const center = components(camera.center || {x:0,y:0,z:0});
    const front = unit(eye.map((value, i) => value - center[i]), [0,-1,0]);
    const suppliedUp = components(camera.up || {x:0,y:0,z:1});
    let right = unit(cross(suppliedUp, front), null);
    if (!right) {
        // The usual world-up direction is parallel to an exact polar view.
        const alternateUp = [0,1,0];
        right = unit(cross(alternateUp, front));
    }
    return {right, up:cross(front,right), front};
}

// Camera updates only replace trace coordinates. The indices, colors, hover
// text and lighting stay attached to the original trace.
function replayModelCameraCoordinates(kind, instances, size, camera, spinAngle = null) {
    const template = replayModelTemplates[kind];
    if (!template) throw new RangeError('Unknown replay model: ' + kind);
    // Both rotating symbols remain upright about the building's vertical axis.
    const screen = spinAngle === null ? replayCameraBasis(camera) : {
        right:[Math.cos(spinAngle), Math.sin(spinAngle), 0],
        up:[0, 0, 1],
        front:[Math.sin(spinAngle), -Math.cos(spinAngle), 0]
    };
    const coordinates = {x:[], y:[], z:[]};
    for (const instance of instances) {
        const [px,py,pz] = instance.position;
        const cosine = Math.cos(instance.heading || 0), sine = Math.sin(instance.heading || 0);
        template.vertices.forEach(([x,y,z], index) => {
            const isArc = kind === 'base' && index >= template.firstArcVertex;
            if (kind === 'target' || isArc) {
                // Targets are authored face-up (XY). The arcs are authored
                // face-forward (XZ), centered on the transmitter tip.
                const pivotHeight = isArc ? replayArcCenterHeight : 0;
                const vertical = isArc ? z - pivotHeight : y;
                const depth = isArc ? -y : z;
                const {right, up, front} = screen;
                coordinates.x.push(px + size * (x*right[0] + vertical*up[0] + depth*front[0]));
                coordinates.y.push(py + size * (x*right[1] + vertical*up[1] + depth*front[1]));
                coordinates.z.push(pz + size * (pivotHeight + x*right[2] + vertical*up[2] + depth*front[2]));
            } else {
                coordinates.x.push(px + size * (cosine*x - sine*y));
                coordinates.y.push(py + size * (sine*x + cosine*y));
                coordinates.z.push(pz + size * z);
            }
        });
    }
    return coordinates;
}

// Topology and state colors usually stay fixed over many playback frames.
const replayModelSurfaces = new Map();
function replayModelSurface(kind, instances) {
    const state = JSON.stringify(instances.map(actor => [actor.label, actor.knowsTarget]));
    const cached = replayModelSurfaces.get(kind);
    if (cached?.state === state) return cached.surface;
    const template = replayModelTemplates[kind];
    const surface = {i:[], j:[], k:[], facecolor:[], text:[]};
    instances.forEach((instance, index) => {
        const offset = index * template.vertices.length;
        surface.text.push(...Array(template.vertices.length).fill(instance.label));
        const accentColor = instance.knowsTarget ? replayTargetAccent : replayActorBlue;
        template.faces.forEach(([a,b,c], index) => {
            surface.i.push(a + offset);
            surface.j.push(b + offset);
            surface.k.push(c + offset);
            const color = template.colors[index];
            surface.facecolor.push(color === 'accent' ? accentColor : color);
        });
    });
    replayModelSurfaces.set(kind, {state, surface});
    return surface;
}

function replayModelTrace(kind, instances, size, camera, spinAngle) {
    return {
        type:'mesh3d', name:{drone:'Drone', silhouette:'Drone', base:'Base station', target:'Target'}[kind],
        meta:{modelKind:kind, instances, size},
        ...replayModelSurface(kind, instances),
        ...replayModelCameraCoordinates(kind, instances, size, camera, spinAngle),
        flatshading:true, showscale:false, showlegend:false,
        lighting:kind === 'target' ? {ambient:1, diffuse:0, specular:0, fresnel:0} :
            {ambient:.88, diffuse:.40, specular:.09, roughness:.82, fresnel:.04},
        lightposition:{x:50,y:-90,z:140}, hovertemplate:'%{text}<extra></extra>'
    };
}

const replayModelKinds = ['drone', 'base', 'target'];
let replaySpinStarted = null, replaySpinOrigin = 0, replayPoseFrame = null;
let lastPoseTrace = null, lastPoseKey = '', appearanceDirty = false;
let appearanceDrawPending = false;

function currentModelSizes() {
    return Object.fromEntries(replayModelKinds.map(kind => [kind, Number($(kind + 'Scale').value)]));
}

function replaySpinAngle(now) {
    if ($('symbolMotion').value !== 'spin') return null;
    if (replaySpinStarted === null) {
        const {eye, center} = camera || DEFAULT_CAMERA;
        replaySpinOrigin = Math.atan2(eye.x - center.x, center.y - eye.y);
        replaySpinStarted = now;
    }
    return replaySpinOrigin + (now - replaySpinStarted) * Math.PI / 3000;
}

function appendReplayActors(traces, positions, active, known, basePosition, baseKnown, targetPosition) {
    const sizes = currentModelSizes();
    const drones = positions.flatMap((position, i) => active[i] ?
        [{position, label:'D' + (i + 1), knowsTarget:Boolean(known[i])}] : []);
    const base = {position:basePosition, label:'BASE', knowsTarget:baseKnown};
    const target = targetPosition ? {position:targetPosition, label:'TARGET', knowsTarget:true} : null;
    const landmarks = target ? [base, target] : [base];
    function pointCoordinates(actors) {
        return {x:actors.map(a => a.position[0]), y:actors.map(a => a.position[1]), z:actors.map(a => a.position[2])};
    }

    const nominalSize = replayModelWidth(worldSize());
    const pose = camera || DEFAULT_CAMERA, spinAngle = replaySpinAngle(performance.now());
    const droneStyle = $('droneStyle').value;
    if (droneStyle === 'simple') {
        traces.push({type:'scatter3d', mode:'markers', name:'Drone', ...pointCoordinates(drones),
            marker:{size:7*sizes.drone, color:drones.map(a => a.knowsTarget ? replayTargetAccent : replayActorBlue),
                line:{color:'#e5eefc', width:1}},
            text:drones.map(a => a.label), hovertemplate:'%{text}<extra></extra>'});
    } else if (drones.length) {
        const template = droneStyle === 'silhouette' ? 'silhouette' : 'drone';
        traces.push(replayModelTrace(template, drones, nominalSize*sizes.drone, pose, spinAngle));
    }
    if ($('landmarkStyle').value === 'simple') {
        traces.push({type:'scatter3d', mode:'markers+text', ...pointCoordinates(landmarks),
            text:landmarks.map(a => a.label), textposition:'top center',
            marker:{size:landmarks.map(a => a === base ? 11*sizes.base : 9*sizes.target),
                color:landmarks.map(a => a === target || a.knowsTarget ? replayTargetAccent : replayActorBlue),
                symbol:landmarks.map(a => a === base ? 'diamond' : 'circle')}});
        return;
    }

    traces.push(replayModelTrace('base', [base], nominalSize*sizes.base, pose, spinAngle));
    if (target) traces.push(replayModelTrace('target', [target], nominalSize*sizes.target, pose, spinAngle));
    const labelAnchor = actor => actor.position[2] + nominalSize * (actor === base ? 1.14*sizes.base : .62*sizes.target);
    traces.push({type:'scatter3d', mode:'text', ...pointCoordinates(landmarks), z:landmarks.map(labelAnchor),
        text:landmarks.map(a => a.label), textposition:'top center', textfont:{color:'#e5eefc'},
        hoverinfo:'skip', showlegend:false});
}

function scheduleReplaySymbolPose() {
    if (replayPoseFrame !== null || mode !== 'replay' || !D || $('landmarkStyle').value !== 'modern') return;
    replayPoseFrame = requestAnimationFrame(updateReplaySymbolPose);
}

function updateReplaySymbolPose(now) {
    replayPoseFrame = null;
    if (mode !== 'replay' || !D || $('landmarkStyle').value !== 'modern') return;
    const graph = $('scene'), scene = graph._fullLayout?.scene?._scene;
    const pose = scene?.getCamera?.();
    if (!pose) return;
    const movable = graph._fullData.filter(trace =>
        ['base', 'target'].includes(trace.meta?.modelKind) && scene.traces?.[trace.uid]?.update);
    if (!movable.length) return;
    const angle = replaySpinAngle(now);
    // Sample the spin at 24 fps. Camera-facing symbols only change after an orbit.
    const key = angle === null ? JSON.stringify(pose) : Math.floor(now * 24 / 1000);
    if (key !== lastPoseKey || lastPoseTrace !== movable[0]) {
        for (const trace of movable) {
            const {modelKind, instances, size} = trace.meta;
            const coordinates = replayModelCameraCoordinates(modelKind, instances, size, pose, angle);
            Object.assign(graph.data[trace.index], coordinates);
            Object.assign(trace, coordinates);
            // Update only the two moving GL meshes. Plotly.react would redraw
            // the building and interrupt the turntable while dragging.
            scene.traces[trace.uid].update(trace);
        }
        scene.glplot.redraw();
        lastPoseTrace = movable[0];
        lastPoseKey = key;
    }
    if (angle !== null || cameraDragging) scheduleReplaySymbolPose();
}

function redrawReplayAppearance() {
    if (mode !== 'replay' || !D) return;
    appearanceDirty = true;
    if (appearanceDrawPending) return;
    appearanceDrawPending = true;
    requestAnimationFrame(async () => {
        try {
            while (appearanceDirty && D && mode === 'replay') {
                appearanceDirty = false;
                await draw(frame);
            }
        } finally {
            appearanceDrawPending = false;
        }
    });
}

async function initializeReplayAppearance() {
    document.documentElement.style.setProperty('--replay-chain', replayChainColor);
    initializeTargetPalettes();
    const status = $('modelSizeStatus'), save = $('saveModelSizes');
    let edits = 0;
    function showSize(kind) {
        $(kind + 'ScaleValue').textContent = Number($(kind + 'Scale').value).toFixed(2) + '×';
    }
    for (const kind of replayModelKinds) {
        $(kind + 'Scale').oninput = () => {
            edits++;
            status.textContent = '';
            showSize(kind);
            redrawReplayAppearance();
        };
    }
    $('droneStyle').onchange = redrawReplayAppearance;
    $('landmarkStyle').onchange = () => {
        $('symbolMotion').disabled = $('landmarkStyle').value === 'simple';
        redrawReplayAppearance();
    };
    $('symbolMotion').onchange = () => {
        replaySpinStarted = null;
        lastPoseKey = '';
        scheduleReplaySymbolPose();
    };
    save.onclick = async () => {
        const atSave = edits;
        save.disabled = true;
        try {
            const response = await fetch('/api/model-sizes', {method:'POST',
                headers:{'Content-Type':'application/json'}, body:JSON.stringify(currentModelSizes())});
            if (!response.ok) throw Error((await response.json()).message || 'Could not save sizes.');
            status.textContent = atSave === edits ? 'Defaults saved.' : 'Previous sizes saved. New changes are unsaved.';
        } catch (error) {
            status.textContent = error.message || 'Could not save sizes.';
        } finally {
            save.disabled = false;
        }
    };
    try {
        if (!PUBLIC_INSPECTOR) {
            const response = await fetch('/api/model-sizes', {cache:'no-store'});
            if (!response.ok) throw Error();
            const sizes = await response.json();
            for (const kind of replayModelKinds) {
                if (!Number.isFinite(sizes[kind])) throw Error();
                $(kind + 'Scale').value = sizes[kind];
                showSize(kind);
            }
        }
    } catch {
        status.textContent = 'Could not load size defaults.';
    } finally {
        for (const kind of replayModelKinds) $(kind + 'Scale').disabled = false;
        save.disabled = Boolean(PUBLIC_INSPECTOR);
        save.hidden = Boolean(PUBLIC_INSPECTOR);
    }
}
