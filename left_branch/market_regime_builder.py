import os
import numpy as np
import pandas as pd

class MarketRegimeBuilder:
    """v2.3 宏观牛熊周期划分器（放置于 left_branch/market_regime_builder.py）：

    基于本地全市场基金池的横截面季度收益率均值构建宏观市场基准，
    生成牛熊周期状态变量：
    - Market_Quarter_Return: 全市场偏股基金季度等权平均收益率
    - Is_Bull_Market: 牛市季度哑变量（1 = 市场上涨期 Market_Quarter_Return > 0，0 = 熊市下跌期）
    - Bear_Dummy: 熊市压力哑变量（1 = 熊市下跌期，0 = 牛市上涨期，便于交乘项经济含义直观解读）
    """

    def build_and_merge(
        self,
        base_extra_ctrl_csv: str = "data/intermediate/fund_controls_2d/factor_fund_extra_controls_2d.csv",
    ) -> pd.DataFrame:
        if not os.path.exists(base_extra_ctrl_csv):
            raise FileNotFoundError(f"❌ 找不到基础控制变量表: {base_extra_ctrl_csv}")

        df = pd.read_csv(base_extra_ctrl_csv, dtype={"MasterFundCode": str})
        df["MasterFundCode"] = df["MasterFundCode"].astype(str).str.strip().str.zfill(6)

        # 清理旧同名列防重复
        drop_cols = ["Market_Quarter_Return", "Is_Bull_Market", "Bear_Dummy"]
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])

        # 按季度截面聚合全市场偏股基金等权平均收益率作为宏观大盘基准
        mkt_q = (
            df.groupby("EndDate", as_index=False)["Fund_Quarter_Return"]
            .mean()
            .rename(columns={"Fund_Quarter_Return": "Market_Quarter_Return"})
            .sort_values("EndDate")
            .reset_index(drop=True)
        )

        # 划分牛熊季度（基准定义：当期市场收益 > 0 为牛市，<= 0 为熊市）
        mkt_q["Is_Bull_Market"] = (mkt_q["Market_Quarter_Return"] > 0).astype(int)
        mkt_q["Bear_Dummy"] = (mkt_q["Market_Quarter_Return"] <= 0).astype(int)

        df_out = df.merge(mkt_q, on="EndDate", how="left")
        df_out.to_csv(base_extra_ctrl_csv, index=False, encoding="utf-8-sig")

        print(f"✅ 宏观牛熊周期指标已自动并入 -> {base_extra_ctrl_csv}")
        print(mkt_q.to_string(index=False))
        return df_out

if __name__ == "__main__":
    MarketRegimeBuilder().build_and_merge()
