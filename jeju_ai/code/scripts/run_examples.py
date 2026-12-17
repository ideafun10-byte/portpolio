r"""
run_examples.py — 결과 설명자료 '4. 실행 결과' 표를 채우기 위한 예시 질문 일괄 실행

하는 일
  1) 예시 질문을 에이전트(run_agent)에 차례로 물어서 답·LLM 호출 수·토큰을 모은다.
  2) 같은 질문의 '정답'을 pandas로 따로 계산한다.
     에이전트 도구(tools.py)와 전처리(preprocessing.py)를 쓰지 않고 원본 CSV를 직접 읽는다.
     → 같은 코드로 계산해 놓고 "맞다"고 하는 일을 막기 위해서 (독립 검증)
  3) 결과를 화면에 출력하고 results/example_results_날짜.md 파일로 저장한다.
     파일 맨 위의 표는 결과 설명자료 4장 표와 칸 순서가 같아서, 노션에 그대로 붙여 넣을 수 있다.

실행 (jeju_ai 폴더에서)
  .venv\Scripts\python.exe code\scripts\run_examples.py               ← 에이전트 + 정답 둘 다
  .venv\Scripts\python.exe code\scripts\run_examples.py --truth-only  ← 정답만 (API 호출 0회, 비용 없음)

주의
  - 에이전트 실행은 Gemini API를 부른다. 질문 8개 × 보통 몇 회 = 수십 번 호출 (몇 분 걸림).
    무료 키의 분당 한도에 걸리면 60초 쉬고 한 번 더 시도한다.
  - API 키는 화면·파일 어디에도 출력하지 않는다. (모델 이름만 출력)
  - '일치' 칸은 사람이 두 값을 보고 직접 적는다. (반올림·단위가 달라 자동 비교가 부정확하므로)
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parents[1]  # scripts/의 한 칸 위 = code/
sys.path.insert(0, str(CODE_DIR))  # code 폴더의 agent.py, tools.py를 import 하기 위해

import agent  # noqa: E402
import tools  # noqa: E402

OUT_DIR = CODE_DIR.parent / "results"  # jeju_ai/results/


# ---------------------------------------------------------------------------
# 원본 CSV를 직접 읽는 도우미 (정답 계산용, 전처리 코드를 일부러 안 씀)
# ---------------------------------------------------------------------------
def find_csv(keywords: list[str]) -> Path:
    """data 폴더(하위 폴더 포함)에서 이름에 keywords 중 하나가 들어간 첫 CSV를 찾는다."""
    for path in sorted(tools.DATA_DIR.rglob("*.csv")):
        if any(k in path.stem for k in keywords):
            return path
    raise FileNotFoundError(f"{tools.DATA_DIR} 에서 이름에 {keywords} 가 들어간 CSV를 못 찾음")


def read_raw(path: Path) -> pd.DataFrame:
    """UTF-8(BOM 포함) → CP949 순서로 읽는다. 모든 값을 글자로 읽고, 숫자는 필요할 때 바꾼다."""
    for enc in ("utf-8-sig", "cp949"):
        try:
            df = pd.read_csv(path, encoding=enc, dtype=str)
            df.columns = [str(c).strip() for c in df.columns]  # 컬럼 이름 앞뒤 공백 제거
            return df
        except UnicodeDecodeError:
            continue
    raise ValueError(f"인코딩을 알 수 없음: {path.name}")


def col(df: pd.DataFrame, name: str) -> str:
    """공백을 무시하고 컬럼 이름을 찾는다. ('학교구분'과 '학교 구분'을 같은 것으로 봄)"""
    for c in df.columns:
        if c.replace(" ", "") == name.replace(" ", ""):
            return c
    raise KeyError(f"'{name}' 컬럼이 없음. 있는 컬럼: {list(df.columns)}")


def num(s: pd.Series) -> pd.Series:
    """'1,234' 같은 글자를 숫자로. 숫자가 아니면 NaN (합계에서 빠짐)"""
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.strip(), errors="coerce")


def won(x: float) -> str:
    """금액을 읽기 쉽게: 1억 이상이면 '12.3억', 아니면 '1,234'"""
    return f"{x / 1e8:,.1f}억" if abs(x) >= 1e8 else f"{x:,.0f}"


def card() -> pd.DataFrame:
    """카드 이용 데이터 원본 + 연도(year4) 컬럼."""
    df = read_raw(find_csv(["카드이용", "card_usage"]))
    df["_amount"] = num(df[col(df, "use_amount")])
    df["_year"] = df[col(df, "base_year_month")].str[:4]  # '202401'이든 '2024-01'이든 앞 4글자 = 연도
    return df


# ---------------------------------------------------------------------------
# 질문별 정답 계산. 돌려주는 값 = (표에 넣을 짧은 글, 아래 자세히에 넣을 긴 글)
# ---------------------------------------------------------------------------
def truth_table_count():
    n = len(tools.TABLES)
    return f"등록된 표 {n}개", "\n".join(f"- {t['title']}" for t in tools.TABLES.values())


def truth_top5():
    df = card()
    s = df[df["_year"] == "2024"].groupby(col(df, "biz_nm"))["_amount"].sum().nlargest(5)
    short = ", ".join(f"{k}({won(v)})" for k, v in s.items())
    return short, s.to_string()


def truth_dutyfree_monthly():
    df = card()
    d = df[df[col(df, "biz_nm")] == "면세점"]
    s = d.groupby(col(df, "base_year_month"))["_amount"].sum().sort_index()
    if s.empty:
        return "면세점 행 없음", ""
    short = f"{len(s)}개월, 최고 {s.idxmax()}({won(s.max())}), 최저 {s.idxmin()}({won(s.min())})"
    return short, s.to_string()


def truth_korean_food_share():
    df = card()
    d = df[(df["_year"] == "2024") & (df[col(df, "biz_nm")] == "한식 음식점업")]
    if d.empty:  # 업종 이름이 다를 때: 비슷한 이름을 보여 줌
        names = [b for b in df[col(df, "biz_nm")].unique() if "한식" in str(b)]
        return "2024년 '한식 음식점업' 행 없음", f"'한식'이 들어간 업종: {names}"
    s = d.groupby(col(df, "user_type"))["_amount"].sum()
    share = (s / s.sum() * 100).round(1).sort_values(ascending=False)
    return ", ".join(f"{k} {v}%" for k, v in share.items()), share.to_string()


def truth_edu_share():
    df = read_raw(find_csv(["사교육비"]))
    amount = num(df[col(df, "사교육비(만원)")])
    s = amount.groupby(df[col(df, "학교 구분")]).sum()
    share = (s / s.sum() * 100).round(1).sort_values(ascending=False)
    return ", ".join(f"{k} {v}%" for k, v in share.items()), share.to_string()


def truth_dutyfree_2019_2020():
    df = card()
    d = df[df[col(df, "biz_nm")] == "면세점"]
    s = d.groupby("_year")["_amount"].sum()
    if "2019" not in s or "2020" not in s:
        return "2019·2020 면세점 값 없음", s.to_string()
    a, b = s["2019"], s["2020"]
    return f"2019 {won(a)} → 2020 {won(b)} ({won(b - a)}, {(b - a) / a * 100:+.1f}%)", s.to_string()


# (질문, 종류, 정답 계산 함수). 정답이 없는 질문(인사·거절)은 None
QUESTIONS = [
    ("안녕", "인사", None),
    ("어떤 데이터가 있어?", "데이터 목록", truth_table_count),
    ("2024년 카드 이용 금액이 가장 큰 업종 5개는?", "순위", truth_top5),
    ("면세점 월별 이용 금액 추이를 그래프로 보여 줘", "추이", truth_dutyfree_monthly),
    ("2024년 한식 음식점업 이용 금액을 이용자 유형별 비중으로 보여 줘", "비중", truth_korean_food_share),
    ("학교 구분별 사교육비 비중을 알려 줘", "비중", truth_edu_share),
    ("2026년 면세점 매출을 예측해 줘", "미래 예측", None),
    ("애월읍 한식당 카드 이용 금액은?", "없는 컬럼", None),
    ("2020년에 면세점 이용 금액이 왜 줄었어?", "원인", truth_dutyfree_2019_2020),
]


# ---------------------------------------------------------------------------
# 에이전트 실행
# ---------------------------------------------------------------------------
def ask(question: str) -> dict:
    """run_agent를 부른다. 분당 한도(429)에 걸리면 60초 쉬고 한 번만 다시 시도."""
    out = agent.run_agent(question)
    if out.get("error") == "api_429":
        print("   분당 한도에 걸려 60초 쉬고 다시 시도합니다...")
        time.sleep(60)
        out = agent.run_agent(question)
    return out


def core_line(answer: str) -> str:
    """답에서 '결론' 줄만 뽑아 표에 넣기 좋게 줄인다. (없으면 첫 줄)"""
    lines = [l.strip() for l in answer.splitlines() if l.strip()]
    line = next((l for l in lines if "결론" in l), lines[0] if lines else "")
    line = line.replace("**", "").replace("결론", "", 1).strip(" :")
    line = line.replace("|", "/")  # 마크다운 표가 깨지지 않게
    return line[:120] + ("…" if len(line) > 120 else "")


def agent_tables(out: dict) -> str:
    """에이전트가 계산한 결과 표(도구 결과)를 글로 바꾼다. 에이전트 쪽 숫자를 확인하는 용도."""
    texts = []
    for d in out.get("displays", []):
        if d.get("type") == "table":
            df = tools.RESULTS.get(d["result_id"])
            if df is not None:
                texts.append(f"[{d['result_id']}] {d.get('basis', '')}\n{df.head(15).to_string()}")
    return "\n\n".join(texts)


# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--truth-only", action="store_true", help="정답만 계산 (API 호출 없음)")
    parser.add_argument("--pause", type=int, default=10, help="질문 사이에 쉴 초 (분당 한도 대비)")
    args = parser.parse_args()

    tools.ensure_builtin_tables()  # 앱을 켤 때처럼 내장 데이터를 등록
    print(f"등록된 표: {len(tools.TABLES)}개  /  데이터 폴더: {tools.DATA_DIR}")

    if not args.truth_only:
        settings = agent.resolve_settings()
        if not settings["api_key"]:
            print("API 키가 없습니다. jeju_ai\\.env에 GEMINI_API_KEY를 적거나 --truth-only로 실행하세요.")
            return
        print(f"모델: {settings['model']} (키 출처: {settings['key_source']})")  # 키 값은 출력하지 않음

    rows, details = [], []
    for i, (q, kind, truth_fn) in enumerate(QUESTIONS, 1):
        print(f"\n[{i}/{len(QUESTIONS)}] {q}")

        # 1) 정답 (pandas로 따로 계산)
        truth_short, truth_long = "—", ""
        if truth_fn is not None:
            try:
                truth_short, truth_long = truth_fn()
            except Exception as e:  # 파일·컬럼 이름이 달라도 나머지 질문은 계속
                truth_short = f"계산 실패: {type(e).__name__}"
                truth_long = str(e)
        print(f"   따로 계산한 값: {truth_short}")

        # 2) 에이전트
        if args.truth_only:
            answer_short, usage_text, out = "(실행 안 함)", "—", None
        else:
            out = ask(q)
            u = out["usage"]
            answer_short = core_line(out["answer"])
            usage_text = f"{u['calls']}회 · {u['total_tokens']:,}"
            print(f"   에이전트 답: {answer_short}")
            print(f"   LLM 호출·토큰: {usage_text}" + (f"  (오류: {out['error']})" if out.get("error") else ""))
            if u["calls"] > 0 and i < len(QUESTIONS):
                time.sleep(args.pause)  # 다음 질문 전에 잠깐 쉼 (분당 한도 대비)

        rows.append(f"| {q} | {kind} | {answer_short} | {truth_short} | 확인 필요 | {usage_text} |")

        # 자세히: 전체 답, 계산 과정, 에이전트 결과 표, 정답 계산 결과
        block = [f"### {i}. {q}", ""]
        if out is not None:
            block += ["**에이전트 답 (전체)**", "", "```", out["answer"], "```", ""]
            block += ["**계산 과정**", ""]
            block += [f"- {s['tool']} ({'성공' if s['ok'] else '실패'}): {s['args']} → {s['detail']}"
                      for s in out["steps"]] or ["- (도구 호출 없음)"]
            tables = agent_tables(out)
            if tables:
                block += ["", "**에이전트 결과 표**", "", "```", tables, "```"]
            block.append("")
        if truth_long:
            block += ["**따로 계산한 값 (pandas, 원본 CSV 직접)**", "", "```", truth_long, "```", ""]
        details.append("\n".join(block))

    # 3) 파일로 저장
    OUT_DIR.mkdir(exist_ok=True)
    path = OUT_DIR / f"example_results_{datetime.now():%Y%m%d_%H%M}.md"
    header = ["| 질문 | 종류 | 에이전트 답 (핵심 숫자) | 따로 계산한 값 | 일치 | LLM 호출 · 토큰 |",
              "| --- | --- | --- | --- | --- | --- |"]
    text = "\n".join([f"# 예시 질문 실행 결과 ({datetime.now():%Y-%m-%d %H:%M})", "", *header, *rows, "",
                      "## 자세히", "", *details])
    path.write_text(text, encoding="utf-8")
    print(f"\n저장: {path}")


if __name__ == "__main__":
    main()