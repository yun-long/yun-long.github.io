const demos = document.getElementById('demos');
const publications = document.getElementById('publications');
const views = document.querySelector('.views');
const dialog = document.getElementById('demo-player');
const player = dialog.querySelector('video');
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');

// Keep each paper and its demo together in the HTML. Build the chronological
// reading view from those same citations and leave direct links in the gallery.
const papers = [];
for (const links of demos.querySelectorAll('[data-papers]')) {
    const article = links.closest('article');
    const names = links.dataset.papers.split('|');
    const firstResource = links.querySelector('a:not(.watch)');
    article.querySelectorAll('.citation').forEach((citation, index) => {
        const paper = citation.querySelector('a').cloneNode(true);
        paper.title = paper.textContent;
        paper.textContent = names[index];
        links.insertBefore(paper, firstResource);

        const project = document.createElement('a');
        project.className = 'extra';
        project.href = '#' + article.id;
        project.textContent = 'View demo →';
        citation.append(project);
        const code = links.querySelector('a[href^="https://github.com/"]');
        if (code) {
            const source = code.cloneNode(true);
            source.className = 'extra';
            citation.append(source);
        }
        papers.push(citation);
    });
}
papers.sort((a, b) => b.dataset.year - a.dataset.year);
publications.append(...papers);
views.hidden = false;

// Previews are short, silent and play once. Fetch only the requested clip.
let activePreview;
function stopPreview() {
    if (!activePreview) return;
    activePreview.pause();
    activePreview.remove();
    activePreview = null;
}
function preview(container, name) {
    if (reducedMotion.matches || navigator.connection?.saveData || dialog.open || demos.hidden) return;
    if (activePreview?.parentElement === container) return;
    stopPreview();
    const video = document.createElement('video');
    video.className = 'moving';
    video.playsInline = true;
    video.muted = true;
    video.setAttribute('aria-hidden', 'true');
    video.src = 'videos/previews/' + name + '.mp4';
    video.onplaying = () => video.classList.add('playing');
    video.onended = () => {
        video.classList.remove('playing');
        setTimeout(() => { if (video === activePreview) stopPreview(); }, 260);
    };
    container.append(video);
    activePreview = video;
    video.play().catch(() => { if (activePreview === video) stopPreview(); });
}
for (const link of demos.querySelectorAll('.preview[data-preview]')) {
    const start = () => preview(link, link.dataset.preview);
    const stop = () => { if (link.contains(activePreview)) stopPreview(); };
    link.addEventListener('pointerenter', event => {
        if (event.pointerType === 'mouse') start();
    });
    link.addEventListener('focus', () => { if (link.matches(':focus-visible')) start(); });
    link.addEventListener('pointerleave', stop);
    link.addEventListener('blur', stop);
}
document.addEventListener('visibilitychange', () => { if (document.hidden) stopPreview(); });
reducedMotion.addEventListener('change', stopPreview);

const race = document.getElementById('racing');
const media = race.querySelector('.race-media');
const poster = media.querySelector('img');
const watch = race.querySelector('.watch');
const caption = document.getElementById('race-caption');
const raceCaption = caption.textContent;
const shots = new Map();
for (const link of race.querySelectorAll('.shots a')) {
    const button = document.createElement('button');
    button.type = 'button';
    if (link.id) button.id = link.id;
    button.append(...link.childNodes);
    button.addEventListener('click', () => selectShot(button, true));
    shots.set(button, link);
    link.replaceWith(button);
}
function selectShot(button, play) {
    const clip = shots.get(button);
    for (const shot of shots.keys()) {
        shot.setAttribute('aria-pressed', String(shot === button));
    }
    stopPreview();
    poster.src = button.querySelector('img').src;
    poster.alt = 'Drone racing · ' + button.textContent.trim();
    caption.textContent = clip.dataset.caption || raceCaption;
    watch.href = clip.href;
    watch.textContent = clip.dataset.action;
    watch.setAttribute('aria-label', 'Play drone racing video · ' + button.textContent.trim());
    if (play) preview(media, clip.dataset.preview);
}

// Deep links from the home page and old paper bookmarks open the correct view.
function showView() {
    const target = document.getElementById(location.hash.slice(1));
    const reading = location.hash === '#papers' || publications.contains(target);
    demos.hidden = reading;
    publications.hidden = !reading;
    document.querySelector('.site-footer a').hash = reading ? '#papers' : '#top';
    for (const link of views.children) {
        if (link.hash === (reading ? '#papers' : '#demos')) link.setAttribute('aria-current', 'true');
        else link.removeAttribute('aria-current');
    }
    stopPreview();
    if (shots.has(target)) selectShot(target, true);
    else if (target === race) selectShot(shots.keys().next().value, false);
    const section = shots.has(target) ? race : target;
    if (section) section.scrollIntoView({block: 'start'});
}
selectShot(shots.keys().next().value, false);
showView();
window.addEventListener('hashchange', showView);

if (!location.hash || location.hash === '#racing') {
    preview(media, 'race');
}

// Seek through the original 3D render as the visitor moves the slider.
const assembly = document.querySelector('.assembly video');
const slider = document.querySelector('.assembly input');
function seekAssembly() {
    if (assembly.readyState >= 1) {
        assembly.currentTime = (assembly.duration - 1 / 30) * slider.valueAsNumber / 100;
    }
}
slider.parentElement.hidden = false;
function loadAssembly() {
    if (assembly.src) return;
    assembly.preload = 'auto';
    assembly.src = 'videos/previews/assembly.mp4';
    assembly.load();
}
slider.addEventListener('pointerdown', loadAssembly);
slider.addEventListener('focus', loadAssembly);
slider.addEventListener('input', () => {
    loadAssembly();
    seekAssembly();
});
assembly.addEventListener('loadedmetadata', seekAssembly);
assembly.addEventListener('error', () => { slider.parentElement.hidden = true; });

// Full movies keep their own audio and native playback controls.
if (dialog.showModal) {
    for (const link of demos.querySelectorAll('a.demo')) {
        link.addEventListener('click', event => {
            if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
            event.preventDefault();
            stopPreview();
            const project = link.closest('article').querySelector('h2').textContent.trim();
            const shot = race.querySelector('[aria-pressed="true"]');
            document.getElementById('demo-title').textContent =
                link === watch && shot.id ? project + ' · ' + shot.textContent.trim() : project;
            player.src = link.href;
            dialog.showModal();
            player.play().catch(() => { /* Native controls are still available. */ });
        });
    }
    dialog.querySelector('button').addEventListener('click', () => dialog.close());
    dialog.addEventListener('click', event => {
        if (event.target === dialog) dialog.close();
    });
    dialog.addEventListener('close', () => {
        player.pause();
        player.removeAttribute('src');
        player.load();
    });
}
