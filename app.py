import json
import sys
import threading
import warnings
from pathlib import Path

import dill
import joblib
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import shap
import sklearn
import streamlit as st
from matplotlib import font_manager
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DOMAIN_PATH = BASE_DIR / "training_domain.json"
FEATURES = [
    "Pe", "Du", "SP", "AC", "AV", "VMA", "VFA", "Ag2.36", "Ag4.75",
    "Ag9.5", "FT", "FC", "FL", "TS", "MT",
]
MODEL_FILES = {
    "MQ model": "MQ_voting_model.joblib",
    "MS model": "MS_voting_model.joblib",
    "FV model": "FV_voting_model.joblib",
    "MQ explainer": "MQ_explainer.dill",
    "MS explainer": "MS_explainer.dill",
    "FV explainer": "FV_explainer.dill",
    "scaler": "scaler.joblib",
}

st.set_page_config(page_title="多目标预测系统", layout="wide")

# 显示中文和负号
CHINESE_FONT_CANDIDATES = [
    "Microsoft YaHei",
    "SimHei",
    "SimSun",
    "Noto Sans CJK SC",
    "Noto Sans CJK TC",
    "Noto Sans CJK JP",
    "Noto Serif CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Micro Hei",
    "WenQuanYi Zen Hei",
    "Arial Unicode MS",
]

@st.cache_resource
def detect_chinese_fonts():
    try:
        font_manager.fontManager = font_manager._load_fontmanager(try_read_cache=False)
    except Exception:
        pass
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    preferred_fonts = [font for font in CHINESE_FONT_CANDIDATES if font in available_fonts]
    dynamic_fonts = sorted(
        font
        for font in available_fonts
        if any(token in font for token in ["Noto Sans CJK", "Noto Serif CJK", "Source Han", "WenQuanYi"])
    )
    return list(dict.fromkeys(preferred_fonts + dynamic_fonts))


@st.cache_resource
def get_plot_lock():
    return threading.RLock()


chinese_fonts = detect_chinese_fonts()
PLOT_LOCK = get_plot_lock()

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = (chinese_fonts or CHINESE_FONT_CANDIDATES) + ["Times New Roman", "DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

def validate_artifact(path: Path) -> dict:
    """Validate that an artifact exists and is not a Git LFS pointer."""
    if not path.is_file():
        raise FileNotFoundError(f"缺少模型文件：{path.name}")

    size = path.stat().st_size
    with path.open("rb") as stream:
        header = stream.read(200)
    if header.startswith(b"version https://git-lfs.github.com/spec/v1"):
        raise RuntimeError(f"{path.name} 仍是 Git LFS 指针，模型内容未下载")
    if size == 0:
        raise RuntimeError(f"{path.name} 是空文件")
    return {"file": path.name, "size_mb": round(size / 1024 / 1024, 2), "status": "可用"}


@st.cache_resource(show_spinner="正在加载预测模型和解释器...")
def load_artifacts():
    diagnostics = []
    artifacts = {}
    for target in ("MQ", "MS", "FV"):
        path = MODELS_DIR / MODEL_FILES[f"{target} model"]
        diagnostics.append(validate_artifact(path))
        artifacts[f"{target}_model"] = joblib.load(path)
    scaler_path = MODELS_DIR / MODEL_FILES["scaler"]
    diagnostics.append(validate_artifact(scaler_path))
    artifacts["scaler"] = joblib.load(scaler_path)

    for target in ("MQ", "MS", "FV"):
        path = MODELS_DIR / MODEL_FILES[f"{target} explainer"]
        try:
            diagnostics.append(validate_artifact(path))
            with path.open("rb") as stream:
                artifacts[f"{target}_explainer"] = dill.load(stream)
        except Exception as exc:
            artifacts[f"{target}_explainer"] = None
            diagnostics.append({"file": path.name, "size_mb": None, "status": f"解释不可用：{type(exc).__name__}"})
    return artifacts, diagnostics


@st.cache_data
def load_training_domain():
    with DOMAIN_PATH.open("r", encoding="utf-8") as stream:
        domain = json.load(stream)
    if domain.get("feature_order") != FEATURES:
        raise ValueError("training_domain.json 的特征顺序与部署模型不一致")
    return domain


try:
    ARTIFACTS, artifact_diagnostics = load_artifacts()
    training_domain = load_training_domain()
except Exception as exc:
    st.error("模型资源加载失败，应用暂时无法提供预测。请检查部署日志和 Git LFS 模型文件。")
    with st.expander("部署诊断信息", expanded=True):
        st.code(f"{type(exc).__name__}: {exc}")
        st.write({name: filename for name, filename in MODEL_FILES.items()})
    st.stop()

MQ_voting_model = ARTIFACTS["MQ_model"]
MS_voting_model = ARTIFACTS["MS_model"]
FV_voting_model = ARTIFACTS["FV_model"]
MQ_explainer_model = ARTIFACTS["MQ_explainer"]
MS_explainer_model = ARTIFACTS["MS_explainer"]
FV_explainer_model = ARTIFACTS["FV_explainer"]
scaler = ARTIFACTS["scaler"]

st.markdown(
    "<div style='background-color:#007BFF;padding:1px;border-radius:5px;text-align:center;'>"
    "<h3 style='color:white;margin:0;font-size:30px;'>马歇尔模量 (MQ)、稳定度 (MS) 与流值 (FV) 预测系统</h3>"
    "</div>",
    unsafe_allow_html=True
)
st.caption("本工具用于材料配合比初筛与科研辅助，不替代标准试验、工程设计审查或现场验证。")
# 1、特征输入
st.markdown(
    "<div style='background-color:orange;padding:1px 10px;border-radius:5px;display:inline-block;margin-top:20px;margin-bottom:20px;'>"
    "<h2 style='color:white;margin:0;font-size:30px;text-align:left;'>输入参数</h2>"
    "</div>",
    unsafe_allow_html=True
)
# 定义纤维类型映射
fiber_type_mapping = {
    1: "玻璃纤维",
    2: "矿物纤维",
    3: "塑料纤维",
    4: "钢纤维",
    5: "碳纤维",
    6: "生物纤维"
}

st.html("""
<style>
    [data-testid="stNumberInput"] input {
        font-size: 30px !important;
    }
</style>
""")


def styled_number_input(label, min_value, max_value, value, step, label_fontsize="20px", key=None):
    # 使用 st.markdown 显示带样式的 label
    st.markdown(f"<span style='font-size: {label_fontsize}; font-weight: normal;'>{label}</span>",
                unsafe_allow_html=True)

    # 使用 st.number_input，并隐藏原始 label
    return st.number_input(
        " ",  # 空字符串会导致 Streamlit 报错，用空格替代
        min_value=min_value,
        max_value=max_value,
        value=value,
        step=step,
        key=key,
        label_visibility="collapsed"
    )


st.markdown("""
<style>
    /* 设置 st.selectbox 下拉框中选中文字和选项字体大小 */
    .stSelectbox div[data-baseweb="select"] > div {
        font-size: 22px;
    }
</style>
""", unsafe_allow_html=True)


def styled_selectbox(label, options, index=0, format_func=None, key=None, label_fontsize="28px", **kwargs):
    # 使用 markdown 显示自定义 label
    st.markdown(f"<span style='font-size: {label_fontsize}; font-weight: normal;'>{label}</span>",
                unsafe_allow_html=True)

    # 使用 st.selectbox，并隐藏原生 label
    return st.selectbox(
        " ",  # 用空字符串替代 label
        options=options,
        index=index,
        format_func=format_func,
        key=key,
        label_visibility="collapsed",
        **kwargs
    )


def validate_inputs(values):
    errors = []
    if not values["Ag2.36"] <= values["Ag4.75"] <= values["Ag9.5"]:
        errors.append("集料级配应满足 Ag2.36 ≤ Ag4.75 ≤ Ag9.5。")

    aggregate_content = 100.0 - values["AC"] - values["FC"]
    if aggregate_content <= 0:
        errors.append("沥青与纤维含量之和必须小于 100%。")
    else:
        minimum_ag236 = 0.062 * aggregate_content
        if values["Ag2.36"] < minimum_ag236 or values["Ag2.36"] > aggregate_content:
            errors.append(
                "为保证 LCA 各组分非负，Ag2.36 应位于 "
                f"{minimum_ag236:.2f}% 至 {aggregate_content:.2f}% 之间。"
            )
    return errors


def find_domain_warnings(values):
    warnings = []
    for feature, limits in training_domain["numeric_features"].items():
        value = float(values[feature])
        if value < limits["min"] or value > limits["max"]:
            warnings.append(
                f"{feature}={value:g} 超出数据库观测范围 "
                f"[{limits['min']:g}, {limits['max']:g}]"
            )
    if values["FT"] not in training_domain["categorical_features"]["FT"]["values"]:
        warnings.append(f"FT={values['FT']} 不属于训练数据库中的纤维类别")
    return warnings


def calculate_shap_results(original_input):
    results = {}
    explainers = {
        "MQ": MQ_explainer_model,
        "MS": MS_explainer_model,
        "FV": FV_explainer_model,
    }
    for target, explainer in explainers.items():
        if explainer is None:
            results[target] = {
                "values": None,
                "base_value": None,
                "error": "解释器未能加载；预测功能仍可使用。",
            }
            continue
        try:
            values = np.asarray(explainer.shap_values(original_input))
            results[target] = {
                "values": values if values.ndim == 1 else values[0],
                "base_value": float(np.asarray(explainer.expected_value).reshape(-1)[0]),
                "error": None,
            }
        except Exception as exc:
            results[target] = {
                "values": None,
                "base_value": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
    return results


with st.expander("部署诊断信息"):
    st.write(
        {
            "Python": sys.version.split()[0],
            "Streamlit": st.__version__,
            "scikit-learn": sklearn.__version__,
            "SHAP": shap.__version__,
            "特征顺序": FEATURES,
            "训练数据行数": training_domain["source"]["rows"],
        }
    )
    st.dataframe(pd.DataFrame(artifact_diagnostics), hide_index=True, use_container_width=True)


# 创建三列布局
col1, col2, col3 = st.columns(3)

with col1:
    AC = styled_number_input("沥青用量 (AC) [wei.%]", 2.0, 15.0, 5.5, 0.1,
                             label_fontsize="28px", key="ac")
    Pe = styled_number_input("针入度 (Pe) [0.1 mm]", 30.0, 110.0, 68.0, 0.1,
                             label_fontsize="28px", key="pe")
    Du = styled_number_input("延度 (Du) [cm]", 20.0, 200.0, 150.0, 1.0,
                             label_fontsize="28px", key="du")
    SP = styled_number_input("软化点 (SP) [℃]", 40.0, 60.0, 49.0, 0.1,
                             label_fontsize="28px", key="sp")
    Ag2_36 = styled_number_input("通过 2.36 mm 筛孔的集料 (Ag2.36) [%]", 0.0, 100.0, 47.0, 0.01,
                                 label_fontsize="24px", key="ag236")

with col2:
    Ag4_75 = styled_number_input("通过 4.75 mm 筛孔的集料 (Ag4.75) [%]", 0.0, 100.0, 60.0, 0.01,
                                 label_fontsize="28px", key="ag475")
    Ag9_5 = styled_number_input("通过 9.5 mm 筛孔的集料 (Ag9.5) [%]", 0.0, 100.0, 80.0, 0.01,
                                label_fontsize="28px", key="ag95")
    AV = styled_number_input("空隙率 (AV) [%]", 0.0, 25.0, 2.8, 0.01,
                             label_fontsize="28px", key="av")
    VMA = styled_number_input("矿料间隙率 (VMA) [%]", 5.0, 70.0, 14.63, 0.01,
                              label_fontsize="28px", key="vma")
    VFA = styled_number_input("沥青饱和度 (VFA) [%]", 10.0, 100.0, 80.0, 0.01,
                              label_fontsize="28px", key="vfa")

with col3:
    FT = styled_selectbox(
        "纤维类型 (FT)",
        options=[1, 2, 3, 4, 5, 6],
        format_func=lambda x: fiber_type_mapping[x],
        index=0,
        key="ft_select",
        label_fontsize="28px"
    )
    FC = styled_number_input("纤维含量 (FC) [wei.%]", 0.0, 7.0, 0.6, 0.01,
                             label_fontsize="28px", key="fc")
    FL = styled_number_input("纤维长度 (FL) [mm]", 0.0, 130.0, 12.0, 0.01,
                             label_fontsize="28px", key="fl")
    TS = styled_number_input("抗拉强度 (TS) [MPa]", 0.0, 10000.0, 3000.0, 0.1,
                             label_fontsize="28px", key="ts")
    MT = styled_number_input("熔融温度 (MT) [℃]", 50.0, 5000.0, 550.0, 1.0,
                             label_fontsize="28px", key="mt")

# 构建输入数据
input_values = {
    "Pe": Pe, "Du": Du, "SP": SP, "AC": AC, "AV": AV, "VMA": VMA,
    "VFA": VFA, "Ag2.36": Ag2_36, "Ag4.75": Ag4_75, "Ag9.5": Ag9_5,
    "FT": FT, "FC": FC, "FL": FL, "TS": TS, "MT": MT,
}
input_frame = pd.DataFrame([[input_values[name] for name in FEATURES]], columns=FEATURES)
domain_warnings = find_domain_warnings(input_values)
if domain_warnings:
    st.warning("当前输入超出训练数据库的观测范围，预测不确定性可能增加：\n\n- " + "\n- ".join(domain_warnings))

st.markdown("""
<style>
    div.stButton > button {
        padding: 10px 20px !important; /* 可选：调整按钮内边距 */
        height: 50px !important;     /* 可选：调整按钮高度 */
        background-color: #E0F7FF !important; /* 背景色改为淡蓝色 */
        color: #000000 !important; /* 暗色主题下保持按钮文字可见 */
        font-weight: bold !important; /* 字体加粗 */
    }
</style>
""", unsafe_allow_html=True)
status_placeholder = st.empty()
prediction_submitted = False
if st.button("预测三个目标", use_container_width=True):
    validation_errors = validate_inputs(input_values)
    if validation_errors:
        for key in ("mq_prediction", "ms_prediction", "fv_prediction", "input_data", "scaled_input", "shap_results"):
            st.session_state.pop(key, None)
        status_placeholder.error("输入校验未通过：\n\n- " + "\n- ".join(validation_errors))
    else:
        status_placeholder.info("正在计算...")
        try:
            scaled_input = scaler.transform(input_frame)
            scaled_frame = pd.DataFrame(scaled_input, columns=FEATURES)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="X does not have valid feature names")
                mq_prediction = MQ_voting_model.predict(scaled_input)[0]
                ms_prediction = MS_voting_model.predict(scaled_input)[0]
                fv_prediction = FV_voting_model.predict(scaled_input)[0]

            st.session_state["mq_prediction"] = float(mq_prediction)
            st.session_state["ms_prediction"] = float(ms_prediction)
            st.session_state["fv_prediction"] = float(fv_prediction)
            st.session_state["input_data"] = input_frame.values.tolist()
            st.session_state["scaled_input"] = scaled_frame.values.tolist()
            st.session_state["shap_results"] = calculate_shap_results(input_frame.values.astype(float))
            prediction_submitted = True
        except Exception as exc:
            status_placeholder.error("预测失败，请查看部署诊断信息。")
            with st.expander("预测错误详情", expanded=True):
                st.code(f"{type(exc).__name__}: {exc}")

# 2、显示结果
st.markdown(
    "<div style='background-color:orange;padding:1px 10px;border-radius:5px;display:inline-block;margin-top:20px;margin-bottom:20px;'>"
    "<h2 style='color:white;margin:0;font-size:30px;text-align:left;'>预测结果</h2>"
    "</div>",
    unsafe_allow_html=True
)
if "mq_prediction" in st.session_state and not np.allclose(
    input_frame.values.astype(float),
    np.asarray(st.session_state["input_data"], dtype=float),
    rtol=0,
    atol=1e-12,
):
    st.warning("输入参数已发生变化，下方仍显示上一次成功预测的结果；请重新点击“预测三个目标”。")

if 'mq_prediction' in st.session_state:
    col_mq, col_ms, col_fv = st.columns(3)

    with col_mq:
        st.markdown("<p style='font-size:25px; font-weight:bold;'>马歇尔模量 (MQ)</p>", unsafe_allow_html=True)
        st.markdown(
            f"<div style='background-color:#f0f0f0;padding:10px;border-radius:5px;text-align:center;'>"
            f"<span style='font-size:25px; font-weight:bold;color:#000000;'>{st.session_state['mq_prediction']:.2f} kN/mm</span></div>",
            unsafe_allow_html=True
        )

    with col_ms:
        st.markdown("<p style='font-size:25px; font-weight:bold;'>马歇尔稳定度 (MS)</p>", unsafe_allow_html=True)
        st.markdown(
            f"<div style='background-color:#f0f0f0;padding:10px;border-radius:5px;text-align:center;'>"
            f"<span style='font-size:25px; font-weight:bold;color:#000000;'>{st.session_state['ms_prediction']:.2f} kN</span></div>",
            unsafe_allow_html=True
        )

    with col_fv:
        st.markdown("<p style='font-size:25px; font-weight:bold;'>马歇尔流值 (FV)</p>", unsafe_allow_html=True)
        st.markdown(
            f"<div style='background-color:#f0f0f0;padding:10px;border-radius:5px;text-align:center;'>"
            f"<span style='font-size:25px; font-weight:bold;color:#000000;'>{st.session_state['fv_prediction']:.2f} mm</span></div>",
            unsafe_allow_html=True
        )

    with st.expander("本次输入与标准化结果"):
        st.write("原始输入")
        st.dataframe(
            pd.DataFrame(st.session_state["input_data"], columns=FEATURES),
            hide_index=True,
            use_container_width=True,
        )
        st.write("经训练 scaler 标准化后的输入")
        st.dataframe(
            pd.DataFrame(st.session_state["scaled_input"], columns=FEATURES),
            hide_index=True,
            use_container_width=True,
        )

# 3、SHAP分析
st.markdown(
    "<div style='background-color:orange;padding:1px 5px;border-radius:5px;display:inline-block;margin-top:20px;margin-bottom:20px;'>"
    "<h2 style='color:white;margin:0;font-size:30px;text-align:left;'>SHAP 解释</h2>"
    "</div>",
    unsafe_allow_html=True
)

if 'mq_prediction' in st.session_state:
    st.info(
        "SHAP 图由各目标对应的代理树模型生成，用于说明模型学习到的局部关联；"
        "它不等同于完整 Voting 集成的严格贡献，也不代表因果关系。"
    )
    original_input = np.asarray(st.session_state["input_data"], dtype=float)
    shap_results = st.session_state.get("shap_results") or calculate_shap_results(original_input)
    st.session_state["shap_results"] = shap_results

    plt.rcParams.update({"font.size": 30, "xtick.labelsize": 30})
    force_columns = st.columns(3)
    for column, target in zip(force_columns, ("MQ", "MS", "FV")):
        with column:
            st.write(f"### SHAP 力图 - {target}")
            result = shap_results[target]
            if result["error"]:
                st.warning(f"{target} 的 SHAP 解释暂不可用，预测结果不受影响。")
                with st.expander(f"{target} SHAP 错误详情"):
                    st.code(result["error"])
            else:
                try:
                    with PLOT_LOCK:
                        force_fig = shap.force_plot(
                            result["base_value"],
                            result["values"],
                            feature_names=FEATURES,
                            matplotlib=True,
                            show=False,
                        )
                        st.pyplot(force_fig, clear_figure=True)
                        plt.close(force_fig)
                except Exception as exc:
                    st.warning(f"{target} 力图绘制失败，预测结果不受影响。")
                    st.code(f"{type(exc).__name__}: {exc}")

    waterfall_columns = st.columns(3)
    for column, target in zip(waterfall_columns, ("MQ", "MS", "FV")):
        with column:
            st.write(f"### SHAP 瀑布图 - {target}")
            result = shap_results[target]
            if result["error"]:
                st.caption("解释器不可用，已跳过该图。")
            else:
                try:
                    with PLOT_LOCK:
                        waterfall_fig = plt.figure()
                        shap.plots.waterfall(
                            shap.Explanation(
                                values=result["values"],
                                base_values=result["base_value"],
                                data=original_input[0],
                                feature_names=FEATURES,
                            ),
                            max_display=15,
                            show=False,
                        )
                        st.pyplot(waterfall_fig)
                        plt.close(waterfall_fig)
                except Exception as exc:
                    st.warning(f"{target} 瀑布图绘制失败，预测结果不受影响。")
                    st.code(f"{type(exc).__name__}: {exc}")

# 定义每个组分的成本、碳足迹和隐含能参数
USD_TO_CNY = 6.78

inventory_data = {
    'Fiber': {
        'Glass fiber': {'cost': 0.63, 'carbon_footprint': 2.04, 'energy_consumption': 48.33},
        'Mineral fiber': {'cost': 3.25, 'carbon_footprint': 0.06, 'energy_consumption': 0.96},
        'Plastic fiber': {'cost': 6.06, 'carbon_footprint': 3.02, 'energy_consumption': 94.5},
        'Steel fiber': {'cost': 6.00, 'carbon_footprint': 2.47, 'energy_consumption': 28.28},
        'Carbon fiber': {'cost': 24.55, 'carbon_footprint': 22.06, 'energy_consumption': 307.4},
        'Bio-fiber': {'cost': 0.60, 'carbon_footprint': 0.87, 'energy_consumption': 25.0}
    },
    'Asphalt': {'cost': 0.77, 'carbon_footprint': 0.29, 'energy_consumption': 4.17},
    'Coarse aggregate': {'cost': 0.043, 'carbon_footprint': 0.0094, 'energy_consumption': 0.068},
    'Fine aggregate': {'cost': 0.027, 'carbon_footprint': 0.014, 'energy_consumption': 0.13},
    'Filler': {'cost': 0.084, 'carbon_footprint': 0.58, 'energy_consumption': 3.08}
}


def get_fiber_params(fiber_type):
    fiber_mapping = {
        1: 'Glass fiber',
        2: 'Mineral fiber',
        3: 'Plastic fiber',
        4: 'Steel fiber',
        5: 'Carbon fiber',
        6: 'Bio-fiber'
    }
    fiber_name = fiber_mapping.get(fiber_type, None)
    if fiber_name:
        return inventory_data['Fiber'][fiber_name]
    else:
        return None


def calculate_lca_components(AC, FC, Ag2_36, FT):
    # 常数
    coarse_agg_density = 2.74  # Coarse aggregate density (g/cm³)
    fine_agg_density = 2.68  # Fine aggregate density (g/cm³)
    filler_density = 2.81  # Filler aggregate density (g/cm³)
    filler_ratio = 0.062  # Ratio of filler to aggregate

    # 计算 Aggregate + Filler content
    agg_filler_content_wei = 100 - AC - FC

    # 计算 Filler content (vol.%)
    filler_content_vol = agg_filler_content_wei * filler_ratio

    # 计算 Fine content (vol.%)
    fine_content_vol = Ag2_36 - filler_content_vol

    # 计算 Coarse content (vol.%)
    coarse_content_vol = 100 - AC - FC - filler_content_vol - fine_content_vol

    # 计算 Aggregate + Filler weight
    agg_filler_weight = (
            coarse_content_vol * coarse_agg_density +
            fine_content_vol * fine_agg_density +
            filler_content_vol * filler_density
    )

    # 计算 Coarse content
    coarse_content_wei = (
            (coarse_content_vol * coarse_agg_density / agg_filler_weight) *
            ((coarse_content_vol + fine_content_vol + filler_content_vol) / 100) * 100
    )

    # 计算 Fine content
    fine_content_wei = (
            (fine_content_vol * fine_agg_density / agg_filler_weight) *
            ((coarse_content_vol + fine_content_vol + filler_content_vol) / 100) * 100
    )

    # 计算 Filler content
    filler_content_wei = (
            (filler_content_vol * filler_density / agg_filler_weight) *
            ((coarse_content_vol + fine_content_vol + filler_content_vol) / 100) * 100
    )

    # 获取纤维参数
    fiber_params = get_fiber_params(FT)

    # 初始化总成本、碳足迹和隐含能
    total_cost = 0
    total_carbon_footprint = 0
    total_energy_consumption = 0

    # 计算 Asphalt 的贡献
    asphalt_params = inventory_data['Asphalt']
    total_cost += AC / 100 * asphalt_params['cost']
    total_carbon_footprint += AC / 100 * asphalt_params['carbon_footprint']
    total_energy_consumption += AC / 100 * asphalt_params['energy_consumption']

    # 计算 Fiber 的贡献
    if fiber_params:
        total_cost += FC / 100 * fiber_params['cost']
        total_carbon_footprint += FC / 100 * fiber_params['carbon_footprint']
        total_energy_consumption += FC / 100 * fiber_params['energy_consumption']

    # 计算 Coarse aggregate 的贡献
    coarse_agg_params = inventory_data['Coarse aggregate']
    total_cost += coarse_content_wei / 100 * coarse_agg_params['cost']
    total_carbon_footprint += coarse_content_wei / 100 * coarse_agg_params['carbon_footprint']
    total_energy_consumption += coarse_content_wei / 100 * coarse_agg_params['energy_consumption']

    # 计算 Fine aggregate 的贡献
    fine_agg_params = inventory_data['Fine aggregate']
    total_cost += fine_content_wei / 100 * fine_agg_params['cost']
    total_carbon_footprint += fine_content_wei / 100 * fine_agg_params['carbon_footprint']
    total_energy_consumption += fine_content_wei / 100 * fine_agg_params['energy_consumption']

    # 计算 Filler 的贡献
    filler_params = inventory_data['Filler']
    total_cost += filler_content_wei / 100 * filler_params['cost']
    total_carbon_footprint += filler_content_wei / 100 * filler_params['carbon_footprint']
    total_energy_consumption += filler_content_wei / 100 * filler_params['energy_consumption']

    return {
        'AC': AC,
        'FC': FC,
        'Coarse content': coarse_content_wei,
        'Fine content': fine_content_wei,
        'Filler content': filler_content_wei,
        'Total cost': total_cost,
        'Total carbon footprint': total_carbon_footprint,
        'Total energy consumption': total_energy_consumption
    }


def plot_contribution_pie_chart(contributions, labels, title, title_fontsize=22):  # 新增参数
    contributions = np.asarray(contributions, dtype=float)
    if not np.all(np.isfinite(contributions)):
        raise ValueError("贡献值包含非有限数值")
    if np.any(contributions < 0):
        raise ValueError("贡献值不能为负数")
    if contributions.sum() <= 0:
        raise ValueError("贡献值之和必须大于零")
    fig, ax = plt.subplots(figsize=(6, 6))

    wedges, texts, autotexts = ax.pie(
        contributions,
        labels=labels,
        autopct='%1.1f%%',
        startangle=90,
        wedgeprops=dict(width=0.3),
        textprops=dict(color="black")
    )

    ax.set_title(title, fontsize=title_fontsize)  # 使用传入的字体大小

    return fig


def styled_metric(label, value, label_fontsize="25px", value_fontsize="35px"):
    st.markdown(f"""
    <div style="font-size: {label_fontsize}; font-weight: bold; margin-bottom: 8px;">
        {label}<br>
        <span style="font-size: {value_fontsize}; font-weight: normal;">{value}</span>
    </div>
    """, unsafe_allow_html=True)


# LCA结果
st.markdown(
    "<div style='background-color:orange;padding:2px 10px;border-radius:5px;display:inline-block;margin-top:20px;margin-bottom:20px;'>"
    "<h2 style='color:white;margin:0;font-size:30px;text-align:left;'>生命周期评价</h2>"
    "</div>",
    unsafe_allow_html=True
)

def render_lca_results(original_input, mq_value):
    ac = original_input[3]
    fc = original_input[11]
    ag2_36 = original_input[7]
    ft_value = int(original_input[10])
    lca_result = calculate_lca_components(ac, fc, ag2_36, ft_value)

    mq_normalized_cost = lca_result["Total cost"] / mq_value
    mq_normalized_carbon = lca_result["Total carbon footprint"] / mq_value
    mq_normalized_energy = lca_result["Total energy consumption"] / mq_value
    total_cost_cny = lca_result["Total cost"] * USD_TO_CNY
    mq_normalized_cost_cny = mq_normalized_cost * USD_TO_CNY

    st.header("样品组成")
    composition_columns = st.columns(3)
    with composition_columns[0]:
        styled_metric("沥青用量", f"{lca_result['AC']:.2f} %")
        styled_metric("粗集料含量", f"{lca_result['Coarse content']:.2f} %")
    with composition_columns[1]:
        styled_metric("纤维含量", f"{lca_result['FC']:.2f} %")
        styled_metric("细集料含量", f"{lca_result['Fine content']:.2f} %")
    with composition_columns[2]:
        styled_metric("纤维类型", fiber_type_mapping.get(ft_value, "未知"))
        styled_metric("矿粉含量", f"{lca_result['Filler content']:.2f} %")

    st.header("LCA 结果")
    st.caption(f"成本按固定汇率 1 USD = {USD_TO_CNY:.2f} CNY 换算，仅用于界面展示。")
    result_columns = st.columns(3)
    with result_columns[0]:
        styled_metric("总成本", f"{total_cost_cny:.2f} CNY/kg")
        styled_metric("MQ 归一化成本", f"{mq_normalized_cost_cny:.2f} CNY/(kN/mm)")
    with result_columns[1]:
        styled_metric("总碳足迹", f"{lca_result['Total carbon footprint']:.2f} kg/kg")
        styled_metric("MQ 归一化碳足迹", f"{mq_normalized_carbon:.2f} kg/(kN/mm)")
    with result_columns[2]:
        styled_metric("总能耗", f"{lca_result['Total energy consumption']:.2f} MJ/kg")
        styled_metric("MQ 归一化能耗", f"{mq_normalized_energy:.2f} MJ/(kN/mm)")

    labels = ["沥青", "纤维", "粗集料", "细集料", "矿粉"]
    fiber_params = get_fiber_params(ft_value)
    contribution_sets = {
        "成本贡献": [
            lca_result["AC"] * inventory_data["Asphalt"]["cost"] / 100,
            lca_result["FC"] * fiber_params["cost"] / 100,
            lca_result["Coarse content"] * inventory_data["Coarse aggregate"]["cost"] / 100,
            lca_result["Fine content"] * inventory_data["Fine aggregate"]["cost"] / 100,
            lca_result["Filler content"] * inventory_data["Filler"]["cost"] / 100,
        ],
        "碳足迹贡献": [
            lca_result["AC"] * inventory_data["Asphalt"]["carbon_footprint"] / 100,
            lca_result["FC"] * fiber_params["carbon_footprint"] / 100,
            lca_result["Coarse content"] * inventory_data["Coarse aggregate"]["carbon_footprint"] / 100,
            lca_result["Fine content"] * inventory_data["Fine aggregate"]["carbon_footprint"] / 100,
            lca_result["Filler content"] * inventory_data["Filler"]["carbon_footprint"] / 100,
        ],
        "能耗贡献": [
            lca_result["AC"] * inventory_data["Asphalt"]["energy_consumption"] / 100,
            lca_result["FC"] * fiber_params["energy_consumption"] / 100,
            lca_result["Coarse content"] * inventory_data["Coarse aggregate"]["energy_consumption"] / 100,
            lca_result["Fine content"] * inventory_data["Fine aggregate"]["energy_consumption"] / 100,
            lca_result["Filler content"] * inventory_data["Filler"]["energy_consumption"] / 100,
        ],
    }

    st.header("贡献占比饼图")
    plt.rcParams.update({
        "font.size": 18,
        "axes.titlesize": 20,
        "axes.labelsize": 18,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
    })
    chart_columns = st.columns(3)
    for column, (title, contributions) in zip(chart_columns, contribution_sets.items()):
        with column:
            try:
                with PLOT_LOCK:
                    figure = plot_contribution_pie_chart(contributions, labels, title)
                    st.pyplot(figure)
                    plt.close(figure)
            except Exception as exc:
                st.warning(f"{title}暂无法绘制。")
                st.code(f"{type(exc).__name__}: {exc}")


if "mq_prediction" in st.session_state:
    original_input = np.asarray(st.session_state["input_data"], dtype=float)[0]
    stored_values = dict(zip(FEATURES, original_input))
    lca_errors = validate_inputs(stored_values)
    mq_value = float(st.session_state["mq_prediction"])
    if lca_errors:
        st.warning("LCA 输入校验未通过，已跳过组成计算和饼图：\n\n- " + "\n- ".join(lca_errors))
    elif not np.isfinite(mq_value) or mq_value <= 0:
        st.warning("预测 MQ 必须大于零，已跳过 MQ 归一化 LCA 指标。")
    else:
        try:
            render_lca_results(original_input, mq_value)
        except Exception as exc:
            st.warning("LCA 计算暂不可用，但三目标预测结果仍然有效。")
            with st.expander("LCA 错误详情"):
                st.code(f"{type(exc).__name__}: {exc}")

if prediction_submitted:
    status_placeholder.success("三目标预测与页面计算完成")
