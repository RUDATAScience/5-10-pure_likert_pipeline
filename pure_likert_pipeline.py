import numpy as np
import pandas as pd
from scipy.stats import entropy
import matplotlib.pyplot as plt
import seaborn as sns

def generate_likert_data(n_samples=100, n_questions=5, max_scale=5):
    """
    ダミーデータの生成（全てが5段階または10段階評価のアンケート）
    """
    np.random.seed(42)
    data = {'user_id': range(1, n_samples + 1)}
    
    # 基本的に正規分布（同調圧力による中心化）で生成
    mean_val = (max_scale + 1) / 2
    for i in range(1, n_questions + 1):
        scores = np.round(np.random.normal(mean_val, 0.8, n_samples))
        data[f'Q{i}'] = np.clip(scores, 1, max_scale).astype(int)
        
    df = pd.DataFrame(data)
    
    # 意図的に「手抜き（認知的疲労）」の回答者を混入させる
    # 例：User 1〜5 はすべて真ん中（ストレートライニング）
    for i in range(5):
        df.loc[i, [f'Q{j}' for j in range(1, n_questions + 1)]] = int(mean_val)
        
    # 例：User 6〜8 は適当にランダム回答（高エントロピー）
    for i in range(5, 8):
        df.loc[i, [f'Q{j}' for j in range(1, n_questions + 1)]] = np.random.randint(1, max_scale + 1, n_questions)
        
    # 例：User 9〜10 は強い意志を持ったマイノリティ（極端な回答を論理的に使い分ける）
    df.loc[8, [f'Q{j}' for j in range(1, n_questions + 1)]] = [1, 1, max_scale, 1, max_scale]
    df.loc[9, [f'Q{j}' for j in range(1, n_questions + 1)]] = [max_scale, max_scale, 1, max_scale, 1]

    return df

def calculate_cognitive_confidence(row, q_cols, max_scale):
    """回答パターンから認知的負荷（確信度β）を逆推定する"""
    scores = row[q_cols].values
    
    # 1. ストレートライニング（Straight-lining）ペナルティ
    # 分散がゼロ（すべて同じ回答）の場合は、思考停止とみなす
    score_var = np.var(scores)
    if score_var == 0:
        return 0.1  # 強いペナルティ
    
    # 2. 回答のエントロピー（ランダム回答の検知）
    # 選択肢の出現頻度からエントロピーを計算。高すぎると適当に答えている可能性がある
    value_counts = pd.Series(scores).value_counts(normalize=True)
    ent = entropy(value_counts)
    
    # 3. 極端な回答（マイノリティ）の保護
    # 1 や max_scale を選ぶことは心理的ハードルが高いため、これらが含まれる場合は確信度を上げる
    extreme_count = sum(1 for s in scores if s == 1 or s == max_scale)
    extreme_bonus = 1.0 + (0.2 * extreme_count)
    
    # 総合的な確信度スコアの算出（分散が適度にあり、エントロピーが極端でなく、極端値を含む）
    # ※ 実務データに合わせてこの重み付けロジックは調整します
    base_confidence = np.clip(score_var, 0.5, 2.0) / (ent + 0.1)
    final_confidence = base_confidence * extreme_bonus
    
    return min(final_confidence, 5.0) # 上限クリップ

def run_pure_likert_pipeline(max_scale=5):
    print(f"=== {max_scale}段階評価アンケート 再評価パイプライン ===")
    
    n_questions = 5
    df_raw = generate_likert_data(n_samples=100, n_questions=n_questions, max_scale=max_scale)
    q_cols = [f'Q{i}' for i in range(1, n_questions + 1)]
    
    print("\n1. 元データ（先頭10件）: 意図的に手抜き回答やマイノリティを混入")
    print(df_raw.head(10))
    
    # 確信度の計算
    df_raw['confidence_weight'] = df_raw.apply(
        lambda row: calculate_cognitive_confidence(row, q_cols, max_scale), axis=1
    )
    
    # ウェイトの正規化（最大値1.0）
    df_raw['confidence_weight'] = df_raw['confidence_weight'] / df_raw['confidence_weight'].max()
    
    print("\n2. 回答パターンから推定された「確信度ウェイト」")
    print(df_raw[['user_id'] + q_cols + ['confidence_weight']].head(10).round(3))
    
    # 特定の設問（例: Q1）の集計比較
    target_q = 'Q1'
    
    # 単純集計
    simple_counts = df_raw[target_q].value_counts().sort_index()
    
    # 重み付き集計
    weighted_counts = df_raw.groupby(target_q)['confidence_weight'].sum().sort_index()
    
    print(f"\n3. 設問 {target_q} の集計結果の比較")
    comparison_df = pd.DataFrame({
        'Conventional Count': simple_counts,
        'Weighted Score': weighted_counts.round(2)
    }).fillna(0)
    print(comparison_df)
    
    # グラフの生成
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    sns.barplot(x=comparison_df.index, y='Conventional Count', data=comparison_df, ax=axes[0], color='skyblue')
    axes[0].set_title(f"Conventional Count (Q1, {max_scale}-Point Scale)\nIllusion of Centralization")
    
    sns.barplot(x=comparison_df.index, y='Weighted Score', data=comparison_df, ax=axes[1], color='salmon')
    axes[1].set_title(f"Re-evaluated Weight (Q1)\nFiltering out Cognitive Fog")
    
    plt.tight_layout()
    plt.savefig(f'pure_likert_{max_scale}pt_result.png')
    print(f"\nグラフを 'pure_likert_{max_scale}pt_result.png' として保存しました。")
    plt.show()

if __name__ == "__main__":
    # 5段階評価のパイプライン実行
    run_pure_likert_pipeline(max_scale=5)
    
    # 10段階評価のパイプライン実行（コメントアウトを外せば実行可能）
    # run_pure_likert_pipeline(max_scale=10)
