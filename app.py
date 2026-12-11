import os, tempfile, json, re, html, math, time, hmac, threading
from collections import Counter, defaultdict
from pathlib import Path
import cv2, numpy as np, streamlit as st, networkx as nx, pandas as pd, requests
from pyvis.network import Network
import streamlit.components.v1 as components
from ultralytics import YOLO
import factory_core as core

st.set_page_config(page_title='Smart Factory Ontology', layout='wide')
st.markdown('<style>.block-container{padding-top:2.2rem;padding-bottom:1rem;max-width:100%}</style>', unsafe_allow_html=True)
st.title('Smart Factory Ontology')
st.caption('YOLOv8 · 프레임별 지식그래프 · 누적 지식그래프 · LLM')

MODEL = Path(__file__).parent / 'models' / 'best.pt'
MAX_FRAMES = 1200          # 서버 보호용 내부 상한 (2초 간격 기준 약 40분 영상)
PREVIEW_W = 854
BG = '#101b2d'

@st.cache_resource
def load_model():
    return YOLO(str(MODEL))

# ---------------------------------------------------------------- 그래프 표시
NODE_STYLE = {   # kind: (색, 모양)
    'instance': ('#38bdf8', 'dot'), 'class': ('#a78bfa', 'box'),
    'process': ('#34d399', 'diamond'), 'frame': ('#fbbf24', 'star'),
}
REL_COLOR = {'spatial': '#5eead4', 'rule': '#f59e0b', 'structural': '#64748b'}

def wrap_positions(nodes, y0, ncol=5, gx=210, gy=120):
    """노드를 여러 줄로 감싸서 배치 (가로로 너무 길어져 글씨가 작아지는 것을 방지)"""
    pos = {}
    for i, v in enumerate(nodes):
        r, c = divmod(i, ncol); m = min(ncol, len(nodes) - r * ncol)
        pos[v] = ((c - (m - 1) / 2) * gx, y0 + r * gy)
    return pos

def snapshot_layout(G):
    """Temporary 그래프 고정 배치: 위=시점·공정, 아래=클래스별 칸(클래스 상자 위에 객체 점), 맨 아래=상위 클래스"""
    kind = lambda n: G.nodes[n].get('kind')
    top = [n for n in G if kind(n) in ('frame', 'process')]
    groups = defaultdict(list)
    for n in G:
        if kind(n) == 'instance': groups[G.nodes[n].get('cls')].append(n)
    cells = sorted(groups); ncol = min(5, max(1, len(cells))); cw, ch = 230, 215
    pos = wrap_positions(top, -170, ncol=4, gx=300)
    for i, c in enumerate(cells):
        r, col = divmod(i, ncol); m = min(ncol, len(cells) - r * ncol)
        cx, cy = (col - (m - 1) / 2) * cw, r * ch
        pos[c] = (cx, cy + 70)
        inst = sorted(groups[c]); k = len(inst)
        for j, n in enumerate(inst):
            pos[n] = (cx + (j - (k - 1) / 2) * 95, cy - 25 + (35 if j % 2 else 0))
    rows = (len(cells) + ncol - 1) // ncol
    rest = [n for n in G if n not in pos]
    pos.update(wrap_positions(rest, rows * ch + 40, ncol=5, gx=210, gy=110))
    return pos

def graph_view(G, pos, height=540):
    net = Network(height=f'{height}px', width='100%', directed=True, bgcolor=BG, font_color='white', cdn_resources='in_line')
    for n, d in G.nodes(data=True):
        color, shape = NODE_STYLE.get(d.get('kind'), ('#94a3b8', 'dot'))
        if d.get('color'): color = d['color']
        x, y = pos.get(n, (0, 0))
        font = {'color': '#0f172a', 'size': d.get('font', 18)} if shape == 'box' else {}
        net.add_node(str(n), label=str(d.get('label', n)), x=float(x), y=float(y), physics=False, shape=shape,
                     size=d.get('size', 14), color=color, font=font,
                     title=html.escape(json.dumps({k: v for k, v in d.items() if k not in ('color', 'size', 'label')}, ensure_ascii=False, default=str)))
    for a, b, d in G.edges(data=True):
        typ = d.get('type', 'structural')
        lbl = '' if d.get('label') in ('instanceOf', 'subClassOf') else d.get('label', '')
        net.add_edge(str(a), str(b), label=lbl, arrows='to', width=d.get('width', 1.5),
                     dashes=typ == 'rule', color=REL_COLOR.get(typ, '#94a3b8'), title=html.escape(d.get('reason', '')))
    net.set_options(json.dumps({
        'physics': {'enabled': False},
        'interaction': {'hover': True, 'navigationButtons': False, 'dragView': True, 'zoomView': True, 'dragNodes': True},
        'nodes': {'font': {'size': 20, 'color': '#ffffff', 'strokeWidth': 5, 'strokeColor': BG}, 'margin': 8},
        'edges': {'font': {'size': 14, 'color': '#e2e8f0', 'strokeWidth': 4, 'strokeColor': BG, 'align': 'middle'},
                  'smooth': {'type': 'curvedCW', 'roundness': 0.18}},
    }))
    toolbar = ('<div style="padding:6px 8px;text-align:right;background:%s">'
               '<button onclick="zoom(1.25)">＋ 확대</button> <button onclick="zoom(0.8)">－ 축소</button> '
               '<button onclick="network.fit()">전체 보기</button></div>'
               '<script>function zoom(f){network.moveTo({scale:network.getScale()*f});}</script>') % BG
    page = net.generate_html()
    page = re.sub(r'(<body[^>]*>)', lambda m: m.group(1) + toolbar, page, count=1)
    if hasattr(st, 'iframe'):
        st.iframe(page, height=height + 60)
    else:
        components.html(page, height=height + 60, scrolling=False)

def build_temp_graph(s, show_super):
    """선택 시점 Temporary 지식그래프 (표시용)"""
    G = nx.MultiDiGraph()
    f = f"t={s['time']}s"; G.add_node(f, kind='frame'); G.add_node(s['process'], kind='process')
    G.add_edge(f, s['process'], label='inProcess')
    for r in s['rows']:
        if not r['in_graph']: continue
        G.add_node(r['id'], kind='instance', cls=r['class'], label=r['id'], confidence=r['confidence'])
        G.add_node(r['class'], kind='class'); G.add_edge(r['id'], r['class'], label='instanceOf')
        if show_super:
            cur = r['class']
            for _ in range(core.CHAIN_DEPTH):
                p = core.PARENT.get(cur)
                if not p: break
                G.add_node(p, kind='class'); G.add_edge(cur, p, label='subClassOf'); cur = p
    for x in s['relations']:
        G.add_edge(x['subject'], x['object'], label=x['relation'], type=x['type'], reason=x['reason'], width=2.5)
    return G

def build_summary_graph(snaps, mode, top_n):
    """누적 지식그래프 (표시용): 같은 관계를 한 개의 선으로 합치고 등장 횟수 표시"""
    G = nx.MultiDiGraph()
    if mode == '클래스 요약':
        cnt = Counter(r['class'] for s in snaps for r in s['rows'] if r['in_graph'])
        for c, n in cnt.items():
            G.add_node(c, kind='class', label=f'{c}\n({n}회 탐지)', font=24)
        rel = Counter()
        for s in snaps:
            cls = {r['id']: r['class'] for r in s['rows']}
            for x in s['relations']:
                rel[(cls[x['subject']], x['relation'], cls[x['object']], x['type'])] += 1
        for (a, r, b, t), n in rel.items():
            G.add_edge(a, b, label=f'{r} ({n})', type=t, width=1 + min(5, n / 20))
        pos = {n: (x * 560, y * 300) for n, (x, y) in nx.circular_layout(sorted(G)).items()} if len(G) > 2 else {n: (i * 300, 0) for i, n in enumerate(G)}
    else:
        seen = Counter(r['id'] for s in snaps for r in s['rows'] if r['in_graph'])
        keep = {i for i, _ in seen.most_common(top_n)}
        cls = {r['id']: r['class'] for s in snaps for r in s['rows']}
        palette = ['#38bdf8', '#f472b6', '#34d399', '#fbbf24', '#a78bfa', '#fb923c', '#4ade80', '#f87171', '#22d3ee', '#e879f9']
        cmap = {c: palette[i % len(palette)] for i, c in enumerate(sorted(set(cls.values())))}
        for i in keep:
            G.add_node(i, kind='instance', cls=cls[i], color=cmap[cls[i]], label=f'{i}\n({seen[i]}회)', size=10 + min(16, seen[i] / 3))
        rel = Counter()
        for s in snaps:
            for x in s['relations']:
                if x['subject'] in keep and x['object'] in keep:
                    rel[(x['subject'], x['relation'], x['object'], x['type'])] += 1
        for (a, r, b, t), n in rel.items():
            G.add_edge(a, b, label=f'{r} ({n})', type=t, width=1 + min(5, n / 10))
        simple = nx.Graph(); simple.add_nodes_from(G); simple.add_edges_from((a, b) for a, b in G.edges())
        pos = {n: (x * 620, y * 340) for n, (x, y) in nx.spring_layout(simple, k=1.6 / max(1, math.sqrt(len(G))), seed=7, iterations=200).items()}
    return G, pos

# ---------------------------------------------------------------- 프레임 표시
CLS_COLORS = {}
def cls_color(c):
    if c not in CLS_COLORS:
        h = (len(CLS_COLORS) * 37) % 180
        CLS_COLORS[c] = tuple(int(v) for v in cv2.cvtColor(np.uint8([[[h, 200, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])
    return CLS_COLORS[c]

def annotate(s, show_rel):
    img = cv2.imdecode(np.frombuffer(s['image'], np.uint8), cv2.IMREAD_COLOR); k = s['scale']
    ctr = {}
    for r in s['rows']:
        x1, y1, x2, y2 = [int(v * k) for v in r['bbox']]; ctr[r['id']] = ((x1 + x2) // 2, (y1 + y2) // 2)
        col = cls_color(r['class']) if r['in_graph'] else (150, 150, 150)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        txt = f"{r['id']} {r['confidence']:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, .5, 1)
        cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, max(th + 6, y1)), col, -1)
        cv2.putText(img, txt, (x1 + 2, max(th + 2, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1, cv2.LINE_AA)
    if show_rel:
        for x in s['relations']:
            a, b = ctr.get(x['subject']), ctr.get(x['object'])
            if not a or not b: continue
            col = (11, 158, 245) if x['type'] == 'rule' else (212, 234, 94)
            cv2.arrowedLine(img, a, b, col, 2, cv2.LINE_AA, tipLength=0.03)
            m = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
            cv2.putText(img, x['relation'], m, cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, x['relation'], m, cv2.FONT_HERSHEY_SIMPLEX, .55, col, 1, cv2.LINE_AA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# ---------------------------------------------------------------- 사이드바
with st.sidebar:
    st.header('사용방법')
    with st.container(border=True):
        st.markdown("""**영상 분석 순서**

1. 영상 파일을 업로드합니다.
2. 프레임 분석 간격과 탐지 신뢰도를 조절합니다.
3. 영상 분석 시작 버튼을 누릅니다.
4. 위쪽 시점 슬라이더로 보고 싶은 장면을 고릅니다.
5. 왼쪽에서 영상·레이블링, 아래에서 지식그래프, 오른쪽에서 LLM 질의응답을 한 화면에서 확인합니다.

**분석 설정 설명**

- **프레임 분석 간격(초):** 몇 초마다 영상의 한 장면을 분석할지 설정합니다. 영상 전체를 이 간격으로 끝까지 분석합니다.
- **YOLO 탐지 신뢰도:** 설정한 점수 이상의 객체만 탐지 결과에 포함합니다.
""")
    st.divider()
    upload = st.file_uploader('영상 업로드', type=['mp4', 'mov', 'avi', 'mkv'])
    interval = st.slider('프레임 분석 간격(초)', 1, 10, 2)
    conf = st.slider('YOLO 탐지 신뢰도', 0.1, 0.9, 0.25, 0.05)
    timeline = st.checkbox('기존 펜팩토리 영상 시간표 적용', False)
    start = st.button('영상 분석 시작', disabled=upload is None, type='primary')

# ---------------------------------------------------------------- 영상 분석
if start:
    for k in ('result', 'answer'): st.session_state.pop(k, None)
    path = cap = None
    holder = st.empty(); box = holder.container(border=True)
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(upload.name).suffix) as f:
            f.write(upload.getbuffer()); path = f.name
        model = load_model(); cap = cv2.VideoCapture(path)
        if not cap.isOpened(): raise ValueError('영상을 열 수 없습니다.')
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); W, H = cap.get(3), cap.get(4); diag = max(1, (W ** 2 + H ** 2) ** .5)
        steps = max(1, int((count - 1) / fps / interval) + 1)
        if steps > MAX_FRAMES:
            box.warning(f'영상이 길어 처음 {MAX_FRAMES * interval}초까지만 분석합니다. 프레임 분석 간격을 늘리면 전체를 분석할 수 있습니다.')
            steps = MAX_FRAMES
        G = nx.MultiDiGraph(); tracker = core.Tracker(); snaps = []; prev = None
        for c, p in core.PARENT.items():
            G.add_node(c, kind='class'); G.add_node(p, kind='class'); G.add_edge(c, p, label='subClassOf')
        status = box.empty(); progress = box.progress(0); live = box.empty()
        scale = min(1, PREVIEW_W / W)
        for k in range(steps):
            t = k * interval; cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps)); ok, frame = cap.read()
            if not ok: break
            dets = core.detect_yolo(frame, model, conf); tracker.update(dets, diag)
            rels = core.infer_relations(dets, diag)
            proc = core.process_at(t) if timeline else 'UnknownProcess'
            prev = core.update_global(k, t, core.graph_dets(dets), [(x['subject'], x['relation'], x['object']) for x in rels], proc, prev, graph=G)
            rows = [{'id': d['id'], 'label': d['raw_cls'], 'class': d['cls'], 'confidence': round(d['conf'], 3),
                     'bbox': [int(v) for v in d['box']], 'in_graph': d['cls'] not in core.GRAPH_EXCLUDE} for d in dets]
            _, jpg = cv2.imencode('.jpg', cv2.resize(frame, None, fx=scale, fy=scale), [cv2.IMWRITE_JPEG_QUALITY, 82])
            snaps.append({'time': t, 'rows': rows, 'relations': rels, 'image': jpg.tobytes(), 'scale': scale, 'process': proc})
            progress.progress((k + 1) / steps)
            status.write(f'분석 중 {t}초 / {int(count / fps)}초 · {len(rows)}개 탐지 · {len(rels)}개 관계')
            if k % 3 == 0: live.image(annotate(snaps[-1], False), width=480)
        if not snaps: raise ValueError('분석 가능한 프레임이 없습니다.')
        st.session_state.result = (snaps, G); holder.empty(); st.toast(f'{len(snaps)}개 시점 분석 완료')
    except Exception as e:
        box.error(f'분석 오류: {e}')
    finally:
        if cap is not None: cap.release()
        if path: os.unlink(path)

# ---------------------------------------------------------------- 한 화면 레이아웃
result = st.session_state.get('result')
snaps, G = result if result else ([], None)

if snaps:
    idx = st.select_slider('분석 시점 선택 (초) — 영상 · 레이블링 · 지식그래프 · LLM이 모두 이 시점 기준으로 바뀝니다',
                           options=list(range(len(snaps))), format_func=lambda i: f"{snaps[i]['time']}초",
                           value=max(range(len(snaps)), key=lambda i: (len(snaps[i]['relations']), len(snaps[i]['rows']))))
    s = snaps[idx]

main, llm = st.columns([3, 1.05], gap='medium')

with main:
    if not snaps:
        st.info('왼쪽에서 영상을 업로드하고 분석을 시작하세요. 분석이 끝나면 이 화면에 영상 분석, 레이블링 확인, 지식그래프가 함께 표시되고 오른쪽에서 LLM에 질문할 수 있습니다.')
    else:
        temp_graph = build_temp_graph(s, show_super=False)
        graph_ids = {n for n, d in temp_graph.nodes(data=True) if d.get('kind') == 'instance'}
        det_ids = {r['id'] for r in s['rows'] if r['in_graph']}
        rel_ok = [x for x in s['relations'] if x['subject'] in graph_ids and x['object'] in graph_ids]

        v, lab = st.columns([1.35, 1], gap='medium')
        with v:
            st.subheader('영상 분석')
            show_rel = st.toggle('프레임 위에 관계 화살표 표시', True)
            st.image(annotate(s, show_rel), caption=f"{s['time']}초 · 공정: {s['process']}", width='stretch')
            st.caption('청록 실선 = 박스 위치로 관측한 관계 · 주황 = 온톨로지 규칙 후보 · 회색 박스 = 그래프 제외(워터마크/글자)')
        with lab:
            st.subheader('레이블링 확인')
            df = pd.DataFrame([{'ID': r['id'], '라벨': r['label'], '신뢰도': r['confidence'],
                                '그래프': '반영' if r['in_graph'] else '제외'} for r in s['rows']])
            if len(df):
                st.dataframe(df, hide_index=True, width='stretch', height=min(330, 38 + 35 * len(df)))
            else:
                st.caption('이 시점에는 탐지된 객체가 없습니다.')
            m1, m2, m3 = st.columns(3)
            m1.metric('탐지 객체', len(s['rows']))
            m2.metric('그래프 반영', f'{len(det_ids & graph_ids)}/{len(det_ids)}' if det_ids else '0')
            m3.metric('관계 반영', f'{len(rel_ok)}/{len(s["relations"])}' if s['relations'] else '0')
            missing = sorted(det_ids - graph_ids); extra = sorted(graph_ids - det_ids)
            if missing or extra or len(rel_ok) != len(s['relations']):
                st.error(f'불일치 발견 · 그래프 누락: {missing} · 탐지에 없는 노드: {extra}')
            else:
                st.success('이 시점의 탐지 객체와 관계가 모두 지식그래프에 그대로 반영되었습니다.')
            st.caption('반영률은 탐지 결과가 그래프에 옮겨졌는지를 보는 값이며 YOLO 정확도(mAP)가 아닙니다. 박스가 실제 물체와 맞는지는 왼쪽 영상에서 직접 확인하세요.')

        st.divider()
        h1, h2 = st.columns([3, 1])
        h1.subheader('Temporary 지식그래프 (선택 시점)')
        sup = h2.toggle('상위 클래스까지 보기', False, help='끄면 객체와 바로 위 클래스만 보여 글씨가 더 크게 보입니다.')
        tg = build_temp_graph(s, show_super=sup)
        graph_view(tg, snapshot_layout(tg))
        st.caption('보라색 상자 = 클래스, 파란 점 = 탐지 객체 · 청록 실선 = 위치 관측 관계 · 주황 점선 = 규칙 후보 · 노드는 마우스로 끌어 옮길 수 있습니다.')

        h1, h2, h3 = st.columns([2, 1.3, 1])
        h1.subheader('누적 지식그래프 (전체 영상)')
        mode = h2.radio('보기 방식', ['클래스 요약', '객체 상세'], horizontal=True)
        top_n = h3.slider('객체 상세 노드 수', 5, 80, 25, 5, disabled=mode == '클래스 요약')
        sg, spos = build_summary_graph(snaps, mode, top_n)
        graph_view(sg, spos)
        st.caption(f'전체 {len(snaps)}개 시점 · 괄호 안 숫자는 등장 횟수 · 원본 그래프 {G.number_of_nodes()}개 노드 / {G.number_of_edges()}개 관계')
        st.download_button('전체 그래프 JSON 다운로드', json.dumps(nx.node_link_data(G), ensure_ascii=False, default=str), 'graph.json')

        st.markdown('##### 선택 시점 관계 근거')
        if s['relations']:
            st.dataframe(pd.DataFrame([{'주체': x['subject'], '관계': x['relation'], '대상': x['object'],
                                        '구분': '위치 관측' if x['type'] == 'spatial' else '규칙 후보', '근거': x['reason']}
                                       for x in s['relations']]), hide_index=True, width='stretch')
        else:
            st.caption('이 시점에는 추론된 관계가 없습니다.')

# ---------------------------------------------------------------- LLM (맨 오른쪽)
with llm:
    with st.container(border=True):
        st.subheader('LLM 질의응답')

        def setting(key, default=''):
            try:
                return st.secrets.get(key, os.getenv(key, default))
            except Exception:
                return os.getenv(key, default)

        base = setting('OLLAMA_URL', 'http://localhost:11434').rstrip('/')
        name = setting('OLLAMA_MODEL', 'qwen3:8b')
        username = setting('OLLAMA_USERNAME'); password = setting('OLLAMA_PASSWORD')
        access_code = setting('LLM_ACCESS_CODE')
        auth = (username, password) if username and password else None
        headers = {'ngrok-skip-browser-warning': 'true'}

        @st.cache_resource
        def llm_lock():
            return threading.Lock()

        st.caption(f'연결 모델: {name}')
        entered_code = st.text_input('LLM 이용 비밀번호', type='password')
        allowed = bool(access_code) and hmac.compare_digest(entered_code, access_code)
        if not allowed:
            st.info('LLM 이용 비밀번호를 입력하세요.')

        if st.button('LLM 연결 확인', disabled=not allowed, width='stretch'):
            try:
                r = requests.get(base + '/api/tags', headers=headers, auth=auth, timeout=15); r.raise_for_status()
                names = [m['name'] for m in r.json()['models']]
                st.success(f'LLM 연결 성공: {name}') if name in names else st.warning('연결 성공, 지정 모델 없음')
            except Exception:
                st.error('Ollama 또는 ngrok 연결 상태를 확인하세요.')

        scope = st.radio('질문 범위', ['선택 시점', '전체 분석 시점'], horizontal=True, disabled=not snaps)
        q = st.text_area('질문', placeholder='로봇팔과 컨베이어의 관계를 설명해줘', max_chars=1000, height=110)
        if not snaps:
            st.caption('영상 분석이 끝나면 질문할 수 있습니다.')

        if st.button('질문하기', type='primary', disabled=not allowed or not q.strip() or not snaps, width='stretch'):
            last = st.session_state.get('last_llm_request', 0)
            if time.time() - last < 30:
                st.warning('30초 후 다시 질문해주세요.')
            else:
                if scope == '선택 시점':
                    evidence = {'time': s['time'], 'process': s['process'],
                                'objects': [{k: r[k] for k in ('id', 'label', 'class', 'confidence', 'bbox')} for r in s['rows'] if r['in_graph']],
                                'relations': s['relations']}
                else:
                    evidence = core.summarize_for_llm(snaps)
                payload = json.dumps(evidence, ensure_ascii=False)
                if len(payload) > 45000:
                    payload = payload[:45000]
                if not llm_lock().acquire(blocking=False):
                    st.warning('다른 질문을 처리 중입니다. 잠시 후 다시 시도하세요.')
                else:
                    st.session_state.last_llm_request = time.time(); st.session_state.pop('answer', None)
                    try:
                        with st.spinner('지식그래프 기반 LLM 분석 중...'):
                            r = requests.post(base + '/api/chat', headers=headers, auth=auth, timeout=180, json={
                                'model': name, 'stream': False, 'think': False, 'options': {'num_predict': 1024},
                                'messages': [
                                    {'role': 'system', 'content': (
                                        '너는 스마트팩토리 분석 전문가이다. 제공된 지식그래프 데이터를 기반으로 한국어로 답변하라. '
                                        '객체 ID와 근거 시각(초)을 표시하라. '
                                        "relations의 type이 'spatial'이면 박스 위치로 관측한 관계, 'rule'이면 온톨로지 규칙 후보이므로 구분해서 설명하라. "
                                        '실제 제어를 단정하지 마라. 데이터에 없는 내용은 모른다고 답하라.')},
                                    {'role': 'user', 'content': q + '\n분석 데이터:\n' + payload}]})
                            r.raise_for_status()
                            st.session_state.answer = r.json()['message']['content']
                    except Exception:
                        st.error('LLM 응답 실패. 연결 상태를 확인하세요.')
                    finally:
                        llm_lock().release()

        if allowed and 'answer' in st.session_state:
            st.markdown('##### LLM 분석 결과')
            st.write(st.session_state.answer)
