const DEFAULT_ITEM_VISIBLE = 20;
let HEROES = [];
let ITEMS = [];
let filteredItems = [];
let currentPage = 1;
let pageSize = DEFAULT_ITEM_VISIBLE;
let selectedItems = {}; // id -> count

function q(id) {
	return document.getElementById(id);
}

async function fetchData() {
	HEROES = await (await fetch('/api/heroes')).json();
	ITEMS = await (await fetch('/api/items')).json();
	filteredItems = ITEMS.slice();
	populateHeroSelect();
	renderItems(filteredItems);
	updateSelectedPanel();
}

function populateHeroSelect() {
	const sel = q('hero-select');
	sel.innerHTML = '';
	if (HEROES.length === 0) {
		const noOption = document.createElement('option');
		noOption.value = '';
		noOption.textContent = 'No heroes available';
		sel.appendChild(noOption);
		sel.disabled = true;
	} else {
		HEROES.forEach((h) => {
			const opt = document.createElement('option');
			opt.value = h.id;
			opt.textContent = h.name;
			sel.appendChild(opt);
		});
	}
	sel.addEventListener('change', () => {
		const h = HEROES.find((x) => x.id == sel.value);
		q('hero-icon').src = h ? h.img : '';
	});
	// set default hero icon
	if (HEROES.length) {
		sel.value = HEROES[0].id;
		q('hero-icon').src = HEROES[0].img;
	}
}

function renderItems(list) {
	const grid = q('items-grid');
	grid.innerHTML = '';
	const total = list.length;
	const totalPages = Math.max(1, Math.ceil(total / pageSize));
	if (currentPage > totalPages) currentPage = totalPages;
	const start = (currentPage - 1) * pageSize;
	const displayList = list.slice(start, start + pageSize);

	displayList.forEach((it) => {
		const div = document.createElement('div');
		div.className = 'item-card';
		div.dataset.id = it.id;
		const title = `${it.name}${it.cost ? ' — ' + it.cost + ' gold' : ''}`;
		div.innerHTML = `<img src="${it.img}" alt="${it.name}" title="${title}" onerror="this.style.opacity=.5"/><div class='name'>${it.name}</div>`;
		const count = selectedItems[it.id] || 0;
		if (count) {
			const b = document.createElement('div');
			b.className = 'item-badge';
			b.textContent = count;
			div.appendChild(b);
			div.classList.add('selected');
		}
		div.addEventListener('click', () => addItemToSelected(it.id));
		grid.appendChild(div);
	});

	q('page-info').textContent = `Page ${currentPage} / ${totalPages}`;
	q('page-prev').disabled = currentPage <= 1;
	q('page-next').disabled = currentPage >= totalPages;
	q('items-count').textContent = total
		? `Showing ${start + 1}-${start + displayList.length} of ${total}`
		: 'No items';
}

function addItemToSelected(id) {
	selectedItems[id] = (selectedItems[id] || 0) + 1;
	updateSelectedPanel();
	const card = document.querySelector(`.item-card[data-id='${id}']`);
	if (card) {
		let badge = card.querySelector('.item-badge');
		if (!badge) {
			badge = document.createElement('div');
			badge.className = 'item-badge';
			card.appendChild(badge);
		}
		badge.textContent = selectedItems[id];
		card.classList.add('selected');
	}
}

function setItemCountInSelected(id, count) {
	if (!count || count <= 0) delete selectedItems[id];
	else selectedItems[id] = count;
	updateSelectedPanel();
	const card = document.querySelector(`.item-card[data-id='${id}']`);
	if (card) {
		const badge = card.querySelector('.item-badge');
		if (selectedItems[id]) {
			if (badge) badge.textContent = selectedItems[id];
			else {
				const b = document.createElement('div');
				b.className = 'item-badge';
				b.textContent = selectedItems[id];
				card.appendChild(b);
			}
			card.classList.add('selected');
		} else {
			if (badge) badge.remove();
			card.classList.remove('selected');
		}
	}
}

function updateSelectedPanel() {
	const el = q('selected-items');
	el.innerHTML = '';
	Object.keys(selectedItems).forEach((id) => {
		const it = ITEMS.find((x) => x.id == id);
		if (!it) return;
		const chip = document.createElement('div');
		chip.className = 'selected-chip';
		chip.dataset.id = id;
		chip.innerHTML = `<img src="${it.img}" alt="${it.name}"/><div class='name'>${it.name}</div>`;
		const qtyWrap = document.createElement('div');
		qtyWrap.className = 'qty';
		const dec = document.createElement('button');
		dec.textContent = '-';
		const span = document.createElement('span');
		span.textContent = selectedItems[id];
		const inc = document.createElement('button');
		inc.textContent = '+';
		const remove = document.createElement('button');
		remove.textContent = '×';
		remove.style.marginLeft = '8px';
		dec.addEventListener('click', () => {
			setItemCountInSelected(id, (selectedItems[id] || 0) - 1);
		});
		inc.addEventListener('click', () => {
			setItemCountInSelected(id, (selectedItems[id] || 0) + 1);
		});
		remove.addEventListener('click', () => {
			setItemCountInSelected(id, 0);
		});
		qtyWrap.appendChild(dec);
		qtyWrap.appendChild(span);
		qtyWrap.appendChild(inc);
		chip.appendChild(qtyWrap);
		chip.appendChild(remove);
		el.appendChild(chip);
	});
}

q('item-filter').addEventListener('input', (e) => {
	const qv = e.target.value.trim().toLowerCase();
	currentPage = 1;
	if (!qv) filteredItems = ITEMS.slice();
	else
		filteredItems = ITEMS.filter(
			(it) =>
				it.name.toLowerCase().includes(qv) ||
				(it.internal_name || '').toLowerCase().includes(qv),
		);
	renderItems(filteredItems);
});

// team-slot helper (small inventory slot for a teammate)
function createSlotElement() {
	const slot = document.createElement('div');
	slot.className = 'team-slot';
	slot.dataset.itemid = '';
	const img = document.createElement('img');
	img.alt = '';
	slot.appendChild(img);
	const inp = document.createElement('input');
	inp.className = 'slot-input';
	inp.type = 'text';
	inp.placeholder = 'type to search...';
	slot.appendChild(inp);

	slot.addEventListener('click', (e) => {
		e.stopPropagation();
		inp.style.display = 'block';
		inp.focus();
	});
	inp.addEventListener('input', () => {
		const v = inp.value.trim().toLowerCase();
		if (!v) {
			delete slot.dataset.itemid;
			img.src = '';
			slot.classList.remove('filled');
			return;
		}
		const f = ITEMS.find(
			(i) =>
				i.name.toLowerCase().includes(v) ||
				(i.internal_name || '').toLowerCase().includes(v),
		);
		if (f) {
			slot.dataset.itemid = f.id;
			img.src = f.img;
			slot.classList.add('filled');
			inp.dataset.match = f.id;
		} else {
			delete inp.dataset.match;
		}
	});
	inp.addEventListener('blur', () => {
		inp.style.display = 'none';
		inp.value = '';
	});
	return slot;
}

// Helpers for allies/enemies UI (team members now have 6 item slots)
function createTeamMemberRow(containerId) {
	const container = q(containerId);
	const row = document.createElement('div');
	row.className = 'team-member';
	const heroSel = document.createElement('select');
	HEROES.forEach((h) => {
		const o = document.createElement('option');
		o.value = h.id;
		o.textContent = h.name;
		heroSel.appendChild(o);
	});
	const slotsWrap = document.createElement('div');
	slotsWrap.className = 'slots';
	for (let i = 0; i < 6; i++) slotsWrap.appendChild(createSlotElement());
	const removeBtn = document.createElement('button');
	removeBtn.type = 'button';
	removeBtn.className = 'secondary remove-btn';
	removeBtn.textContent = 'Remove';
	removeBtn.addEventListener('click', () => row.remove());
	row.appendChild(heroSel);
	row.appendChild(slotsWrap);
	row.appendChild(removeBtn);
	container.appendChild(row);
}

q('add-ally').addEventListener('click', () =>
	createTeamMemberRow('allies-container'),
);
q('add-enemy').addEventListener('click', () =>
	createTeamMemberRow('enemies-container'),
);

q('recommend-btn').addEventListener('click', async () => {
	const my_hero_id = Number(q('hero-select').value);
	const my_item_ids = [];
	Object.entries(selectedItems).forEach(([id, cnt]) => {
		for (let i = 0; i < cnt; i++) my_item_ids.push(Number(id));
	});
	const my_time = Number(document.querySelector('#time').value) || 0;
	function readTeam(containerId) {
		return Array.from(q(containerId).querySelectorAll('.team-member')).map(
			(r) => {
				console.debug('Processing team-member row:', r);
				const heroSelect = r.querySelector('select');
				if (!heroSelect || heroSelect.disabled) {
					console.error('Invalid team-member row detected:', r);
					return null; // Skip invalid rows
				}
				const hero_id = Number(heroSelect.value);
				const item_ids = Array.from(r.querySelectorAll('.team-slot'))
					.map((s) => Number(s.dataset.itemid || 0))
					.filter((x) => x > 0);
				return { hero_id, item_ids };
			},
		);
	}
	const payload = {
		my_hero_id,
		my_item_ids,
		allies: readTeam('allies-container'),
		enemies: readTeam('enemies-container'),
		my_time,
	};
	q('recommend-btn').disabled = true;
	try {
		const res = await fetch('/api/recommend', {
			method: 'POST',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify(payload),
		});
		const data = await res.json();
		showResults(data.recommended);
	} catch (err) {
		alert('Request failed: ' + err);
	} finally {
		q('recommend-btn').disabled = false;
	}
});

function showResults(list) {
	const el = q('results');
	el.innerHTML = '';
	list.forEach((it) => {
		const card = document.createElement('div');
		card.className = 'item-card';
		card.innerHTML = `<img src="${it.img}" alt="${it.name}" onerror="this.style.opacity=.5"/><div class='name'>${it.name}</div>`;
		el.appendChild(card);
	});
}

// initial setup
fetchData();
