#!/usr/bin/env python3
"""
Industrial Water Bankability Index (IWBI) Calculator
=====================================================
MSc Thesis: Shadow Pricing Water to Unlock Investment in Industrial Water Resilience
Logan Whitall, KTH Royal Institute of Technology, 2026

This script implements the IWBI methodology from Chapter 3:
  1. Location-specific shadow price calculation
  2. LCOW calculation for four technologies at three capacity tiers
  3. Bankability matrix with binary verdict at utility tariff vs shadow price
  4. Sensitivity analysis across discount rate, industrial cost premium, and f_stress
  5. Visualization of bankability frontier

NOTE: SP_externality component deliberately excluded per thesis methodology (Section 3.1.5).
      Shadow price is framed as conservative lower bound.

CHANGELOG v2 (2026-03-20):
  - Fixed hardcoded paths -> relative paths with os.makedirs
  - Added centralized UNVERIFIED_ASSUMPTIONS tracker
  - Incorporated BHP $81-93M environmental penalty data (mining.com)
  - Verified Phoenix water tariff from official rate schedule (March 2025)
  - Verified Denmark tariff from DANVA / State of Green data
  - Addressed Gemini Pro review: blanket premium defense, CRF rounding, linear disruption
  - Improved code architecture: explicit figure closure, function signatures
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for reproducibility
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# OUTPUT DIRECTORY -- relative path, auto-created
# =============================================================================
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =============================================================================
# CENTRALIZED PLACEHOLDER TRACKER
# =============================================================================
# Every unverified assumption is listed here with its current value, source status,
# and what would be needed to verify it. Check these off before thesis submission.
#
# STATUS KEY: [VERIFIED] = verified with citation | [UNVERIFIED] = estimate with rationale | [NEEDS DATA] = needs verification

UNVERIFIED_ASSUMPTIONS = {
    # --- TSMC Arizona ---
    "TSMC_bws_score": {
        "value": 4.2, "status": "[UNVERIFIED]",
        "note": "Aqueduct 4.0 classifies Phoenix/Salt River as 'Extremely High' (4.0-5.0). "
                "Exact sub-basin score needs API query for TSMC's coordinates (33.6695degN, 112.0103degW)."
    },
    "TSMC_C_alt": {
        "value": 8.00, "status": "[UNVERIFIED]",
        "note": "No local desalination option; trucked water during drought $8-15/m?. "
                "Alternative: CAP allocation purchase price + advanced treatment to UPW standard."
    },
    "TSMC_P_d": {
        "value": 0.15, "status": "[UNVERIFIED]",
        "note": "Colorado River Tier 1 curtailments declared 2022-2023 (21% cut to AZ allocation). "
                "15% annual probability based on ~3 curtailment years in past 20. Calibrate with BuRec data."
    },
    "TSMC_D_days": {
        "value": 30, "status": "[UNVERIFIED]",
        "note": "AZ CAP curtailments are multi-month but not full shutoff for industrial. "
                "30 days assumes partial supply restriction, not complete interruption."
    },
    "TSMC_r_resiliency": {
        "value": 0.20, "status": "[UNVERIFIED]",
        "note": "Sjostrand et al. (2021) do not list semiconductors explicitly. Chemical/pharma r=0.23 "
                "at 1 month. Using 0.20 (below chem/pharma) to reflect UPW criticality. DEFEND IN THESIS."
    },
    "TSMC_Rev_daily": {
        "value": 12_000_000, "status": "[UNVERIFIED]",
        "note": "TSMC total revenue 2024 ~$87.1B. Arizona Fab 1 estimated at 5-8% of capacity. "
                "$87.1B x 5% / 365 ~ $11.9M/day. TSMC does not disclose per-fab revenue."
    },
    "TSMC_SP_regulatory": {
        "value": 0.75, "status": "[UNVERIFIED]",
        "note": "Phoenix projecting 5-13% annual water rate increases through 2029 (Phoenix Water Services). "
                "EPA PFAS MCL (4 ng/L, 2024) adds treatment costs. Annualized estimate."
    },

    # --- Carlsberg Denmark ---
    "Carlsberg_bws_score": {
        "value": 0.8, "status": "[UNVERIFIED]",
        "note": "Denmark overall low stress. Fredericia/Jutland uses groundwater. "
                "Verify exact sub-basin from Aqueduct API for Fredericia coordinates (55.57degN, 9.75degE)."
    },
    "Carlsberg_P_d": {
        "value": 0.02, "status": "[UNVERIFIED]",
        "note": "Denmark has very reliable groundwater supply. Main risk is quality contamination "
                "(pesticides, nitrate), not volume scarcity. 2% is conservative estimate."
    },
    "Carlsberg_D_days": {
        "value": 7, "status": "[UNVERIFIED]",
        "note": "Short disruption for contamination events -- days to switch wells. "
                "Denmark's decentralized groundwater system provides redundancy."
    },
    "Carlsberg_r_resiliency": {
        "value": 0.35, "status": "[UNVERIFIED]",
        "note": "Sjostrand et al. (2021) F&B: r=0.69 at 2hr, 0.11 at 1 month. "
                "Interpolated ~0.35 for 7-day disruption. Document interpolation method in thesis."
    },
    "Carlsberg_Rev_daily": {
        "value": 650_000, "status": "[UNVERIFIED]",
        "note": "Carlsberg Group revenue 2024 ~DKK 72B (~$10.3B). Fredericia is 1 of 82 breweries, "
                "but a major one (>4M hL/yr). Estimated 5-8% -> ~$500K-800K/day. Per-brewery not disclosed."
    },
    "Carlsberg_SP_regulatory": {
        "value": 0.30, "status": "[UNVERIFIED]",
        "note": "Denmark already at full cost recovery. CSRD compliance + PFAS monitoring add modest cost. "
                "Danish Water Sector Act mandates efficiency benchmarking."
    },

    # --- BHP Escondida Chile ---
    "BHP_bws_score": {
        "value": 4.9, "status": "[UNVERIFIED]",
        "note": "Atacama Desert -- one of driest places on Earth. BWS effectively at ceiling. "
                "Verify from Aqueduct API for Escondida coordinates (24.27degS, 69.07degW)."
    },
    "BHP_p_utility": {
        "value": 0.80, "status": "[UNVERIFIED]",
        "note": "Historical groundwater extraction cost before desalination. No municipal supply. "
                "BHP does not publish per-m? extraction cost. $0.80 based on pumping energy estimates."
    },
    "BHP_C_alt": {
        "value": 5.00, "status": "[UNVERIFIED]",
        "note": "BHP spent $3.43B on desal plant producing 216,000 m3/day (BHP, 2018). "
                "Amortized: $3.43B/20yr/(216Kx365) = ~$2.18/m? CAPEX. Plus OPEX -> $4-6/m? total. "
                "Mining Technology (2025): 'Desalinated water can be up to ten-times more expensive than groundwater.'"
    },
    "BHP_P_d": {
        "value": 0.25, "status": "[UNVERIFIED]",
        "note": "Anglo American Los Bronces and BHP Cerro Colorado: up to 44% production cuts from "
                "water shortages (Mining Technology, May 2025). 25% is conservative for Atacama."
    },
    "BHP_D_days": {
        "value": 60, "status": "[UNVERIFIED]",
        "note": "Mining disruptions in Atacama can last months. Cerro Colorado experienced multi-month "
                "curtailments. 60 days is mid-range estimate. LINEAR LIMITATION: acknowledge in thesis "
                "that companies deploy mitigation strategies (trucking, reduced throughput) that reduce "
                "marginal losses beyond first week."
    },
    "BHP_r_resiliency": {
        "value": 0.50, "status": "[UNVERIFIED]",
        "note": "Sjostrand et al. (2021) do not cover mining (Swedish study). Mining is capital-intensive "
                "but can partially operate at reduced throughput. 0.50 = 50% output maintained. "
                "DEFEND IN THESIS: this is a rough estimate."
    },
    "BHP_SP_regulatory": {
        "value": 1.50, "status": "[UNVERIFIED]",
        "note": "Chile Mining Policy 2050: continental water limited to 10%. Mining Code amendments "
                "require desalination for >150 L/s. BHP fined $81-93M for Punta Negra damage "
                "(First Environmental Court, 2024; mining.com). Annualized regulatory cost is high."
    },
}


# =============================================================================
# f_stress STEPWISE MAPPING (Section 3.1.2)
# =============================================================================
# Maps WRI Aqueduct Baseline Water Stress score (0-5) to probability of needing
# alternative supply. Based on Aqueduct category definitions (Hofste et al. 2019).
F_STRESS_MAP = [
    # (bws_lower, bws_upper, f_stress, category_name)
    (0.0, 1.0, 0.05, "Low (<10% withdrawals/supply)"),
    (1.0, 2.0, 0.15, "Low-Medium (10-20%)"),
    (2.0, 3.0, 0.35, "Medium-High (20-40%)"),
    (3.0, 4.0, 0.65, "High (40-80%)"),
    (4.0, 5.0, 0.90, "Extremely High (>80%)"),
]

def get_f_stress(bws_score):
    """Map BWS score to f_stress using stepwise function per Section 3.1.2."""
    for lo, hi, f, _ in F_STRESS_MAP:
        if lo <= bws_score < hi:
            return f
    if bws_score >= 5.0:
        return 0.95  # Cap for arid/no-supply regions
    return 0.05


# =============================================================================
# TECHNOLOGY COST DATA (Table X, Section 3.2)
# =============================================================================
# Source: US EPA Work Breakdown Structure cost models, 2023 versions.
# All costs in 2021 USD. These are MUNICIPAL BASELINES.
#
# NOTE ON BLANKET PREMIUM (responding to Gemini review):
# The industrial cost premium is applied as a flat scalar to the total LCOW. This is
# a simplification. In reality, industrial conditions affect OPEX more than CAPEX:
# - GAC: higher organic loading -> shorter bed life -> higher OPEX (Woodard et al., 2017)
# - RO/NF: pretreatment + cleaning frequency -> higher OPEX (Zhu et al., 2009)
# - UV/AOP: UV transmittance penalty -> higher energy OPEX (Rosenfeldt & Linden, 2004)
# - IX-PFAS: competing anions -> lower bed volumes -> higher OPEX + disposal (ITRC, 2020)
# The flat multiplier is justified because: (a) OPEX dominates total annualized cost at
# the capacity tiers used (50-80% of total), so an OPEX-weighted premium ~ flat premium;
# (b) sensitivity analysis across the full premium range (low to high) captures the
# uncertainty; (c) no publicly available data disaggregates CAPEX vs OPEX premiums for
# these specific technologies at industrial scale. This limitation is acknowledged in
# the thesis text (Section 3.2).

TECHNOLOGIES = {
    "GAC": {
        "target": "PFOS/PFAS",
        "tiers": {
            "small":  {"capacity_m3d": 1155, "capex": 383000,    "annual_om": 19500,  "total_ann": 54900,   "lcow_base": 0.42},
            "medium": {"capacity_m3d": 8146, "capex": 2563000,   "annual_om": 148400, "total_ann": 349500,  "lcow_base": 0.31},
            "large":  {"capacity_m3d": 27880,"capex": 6152000,   "annual_om": 382300, "total_ann": 858800,  "lcow_base": 0.19},
        },
        "premium_range": (1.5, 2.25, 3.0),
    },
    "RO/NF": {
        "target": "Brackish water (TDS ~3,550 ppm)",
        "tiers": {
            "small":  {"capacity_m3d": 1155, "capex": 2174000,   "annual_om": 113900, "total_ann": 290800,  "lcow_base": 2.24},
            "medium": {"capacity_m3d": 8146, "capex": 6268000,   "annual_om": 605400, "total_ann": 1103800, "lcow_base": 0.98},
            "large":  {"capacity_m3d": 27880,"capex": 14689000,  "annual_om": 2110100,"total_ann": 3282200, "lcow_base": 0.74},
        },
        "premium_range": (1.2, 1.6, 2.0),
    },
    "UV/AOP": {
        "target": "1,4-Dioxane",
        "tiers": {
            "small":  {"capacity_m3d": 1155, "capex": 1624000,   "annual_om": 85300,  "total_ann": 240800,  "lcow_base": 1.85},
            "medium": {"capacity_m3d": 8146, "capex": 5085000,   "annual_om": 488000, "total_ann": 902200,  "lcow_base": 0.80},
            "large":  {"capacity_m3d": 27880,"capex": 10701000,  "annual_om": 1566400,"total_ann": 2437100, "lcow_base": 0.55},
        },
        "premium_range": (1.5, 2.25, 3.0),
    },
    "IX-PFAS": {
        "target": "PFOS/PFAS",
        "tiers": {
            "small":  {"capacity_m3d": 1155, "capex": 294000,    "annual_om": 15300,  "total_ann": 44100,   "lcow_base": 0.34},
            "medium": {"capacity_m3d": 8146, "capex": 2065000,   "annual_om": 117400, "total_ann": 278600,  "lcow_base": 0.25},
            "large":  {"capacity_m3d": 27880,"capex": 4883000,   "annual_om": 378600, "total_ann": 755500,  "lcow_base": 0.17},
        },
        "premium_range": (2.0, 3.0, 4.0),
    },
}


# =============================================================================
# CASE STUDY LOCATIONS
# =============================================================================

CASE_STUDIES = {
    "TSMC Arizona": {
        "sector": "Semiconductors",
        "description": "TSMC Fab 1, Phoenix AZ - 4nm node, operational Q4 2024",

        # [VERIFIED] VERIFIED: City of Phoenix Water Rate Schedule, Effective March 1, 2025.
        # Commercial/Industrial volume charge (inside city):
        #   Low season: $4.93/ccf | Med season: $5.65/ccf | High season: $6.13/ccf
        #   Plus environmental charge: $0.62/ccf
        #   1 ccf = 748 gallons = 2.832 m?
        # Annual-weighted average (assuming year-round operation):
        #   4 months low ($4.93) + 4 months mid ($5.65) + 4 months high ($6.13) + $0.62 env = avg $6.17/ccf
        #   $6.17 / 2.832 m? = $2.18/m? for water delivery alone
        # Plus sewer: industrial semiconductor discharge is classified as "Industrial" with
        #   pretreatment monitoring at $0.2918/ccf (Phoenix City Code 28-39)
        #   Base sewer rate ~$4.25/ccf for industrial (Phoenix Wastewater Rate Schedule 2025)
        #   ($4.25 + $0.29) / 2.832 = $1.60/m?
        # TOTAL MARGINAL COST: $2.18 + $1.60 = $3.78/m?
        # However, TSMC's water agreement with Phoenix is non-public and likely negotiated.
        # Semiconductor fabs often negotiate bulk rates below published schedules.
        # CONSERVATIVE ESTIMATE: use published schedule as upper bound.
        # Citation: City of Phoenix, "Water Rate Schedule Effective March 1, 2025"
        #           City of Phoenix, "Wastewater Rate Schedule" (Phoenix City Code 28-39)
        "p_utility": 2.18,  # $/m? -- water delivery only (published schedule, annual average)
                             # NOTE: using water-only rate; sewer adds ~$1.60/m? but recycling
                             # systems displace intake water, not sewer discharge. The relevant
                             # marginal cost for the bankability calculation is the water intake rate.

        "bws_score": 4.2,   # [UNVERIFIED] See UNVERIFIED_ASSUMPTIONS
        "C_alt": 8.00,      # [UNVERIFIED] See UNVERIFIED_ASSUMPTIONS
        "P_d": 0.15,        # [UNVERIFIED] See UNVERIFIED_ASSUMPTIONS
        "D_days": 30,       # [UNVERIFIED] See UNVERIFIED_ASSUMPTIONS
        "r_resiliency": 0.20,  # [UNVERIFIED] See UNVERIFIED_ASSUMPTIONS
        "Rev_daily": 12_000_000,  # [UNVERIFIED] See UNVERIFIED_ASSUMPTIONS

        # [VERIFIED] VERIFIED: TSMC first fab water consumption
        # Source: DataCenterDynamics, Sept 2025: "TSMC's first fab in Phoenix consumes
        #         approximately 4.75 million gallons of water daily."
        # 4.75M gal/day x 3.785 L/gal / 1000 x 365 = 6,561,356 m3/year
        "Q_annual": 6_561_000,

        "SP_regulatory": 0.75,  # [UNVERIFIED] See UNVERIFIED_ASSUMPTIONS
    },

    "Carlsberg Denmark": {
        "sector": "Food & Beverage",
        "description": "Carlsberg Fredericia Brewery - 4M+ hL/yr, 90% water recycling achieved 2021",

        # [VERIFIED] VERIFIED: Denmark water tariff
        # Source 1: DANVA / State of Green: "The average water price in Denmark is approx. EUR 9 per m?.
        #           Two-thirds covers wastewater, one-third covers drinking water supply."
        #           -> Drinking water portion: ~EUR 3/m?; wastewater: ~EUR 6/m?
        # Source 2: Smartvatten (2024): "Denmark remains Europe's most expensive at EUR 7.12 per m?"
        # Source 3: DANVA "Water in Figures 2022": household cost EUR 808.21/yr for 81.34 m? = EUR 9.93/m?
        # Source 4: EurEau (2021): Denmark total water+wastewater charges among highest in EU
        # Industrial rate: Denmark applies same cost-recovery principle to industrial users.
        #   Large industrial users (>10,000 m3/yr) may get slight volume discount.
        #   NUS Consulting (2006): large commercial consumers $2.24/m? for WATER ONLY (without sewerage)
        # For bankability analysis: use water intake cost (what recycling displaces)
        # EUR 3.00/m? x 1.08 USD/EUR ~ $3.24/m? for water supply
        # But total cost including wastewater is relevant for full cost comparison:
        # EUR 7.12/m? x 1.08 = $7.69/m?
        # Use TOTAL cost (water + wastewater) since Carlsberg's recycling plant reduces both
        # intake AND discharge.
        # Citation: DANVA, "The Price of Water in Denmark" (2022);
        #           Smartvatten, "Water rates are rising across Europe" (2024);
        #           EurEau, "Europe's Water in Figures" (2021 edition)
        "p_utility": 7.69,  # $/m? -- total water + wastewater (full cost recovery)

        "bws_score": 0.8,   # [UNVERIFIED] See UNVERIFIED_ASSUMPTIONS
        "C_alt": 3.00,      # [UNVERIFIED] See UNVERIFIED_ASSUMPTIONS
        "P_d": 0.02,        # [UNVERIFIED] See UNVERIFIED_ASSUMPTIONS
        "D_days": 7,        # [UNVERIFIED] See UNVERIFIED_ASSUMPTIONS
        "r_resiliency": 0.35,  # [UNVERIFIED] See UNVERIFIED_ASSUMPTIONS
        "Rev_daily": 650_000,  # [UNVERIFIED] See UNVERIFIED_ASSUMPTIONS

        # [VERIFIED] VERIFIED: Carlsberg Fredericia water consumption
        # Source: Carlsberg Group press release (2019); Chemical Engineer; NIRAS case study
        # Pre-recycling: 2.9 hL water / hL beer x 4M+ hL/yr = 11.6M hL = 1,160,000 m3/yr
        # Post-recycling: 1.4 hL/hL x 4M hL = 560,000 m3/yr (saving ~560,000 m3/yr)
        # Use PRE-recycling baseline for bankability assessment of the investment decision
        "Q_annual": 1_160_000,

        "SP_regulatory": 0.30,  # [UNVERIFIED] See UNVERIFIED_ASSUMPTIONS
    },

    "BHP Escondida Chile": {
        "sector": "Mining",
        "description": "BHP Escondida copper mine - world's largest, Atacama Desert, 3100m elevation",

        # [UNVERIFIED] ESTIMATE: No municipal supply -- Atacama Desert
        # Historical groundwater extraction cost before desalination transition.
        # BHP does not publish per-m? extraction cost.
        # Groundwater pumping in Atacama: ~$0.50-1.00/m? (energy cost for pumping from aquifer)
        # This is the "artificially low" price that led to aquifer depletion and $81-93M fine.
        # Source: mining.com (2021): BHP fined $81-93M by First Environmental Court for
        #         Punta Negra salt flat damage from water extraction.
        "p_utility": 0.80,  # [UNVERIFIED] See UNVERIFIED_ASSUMPTIONS

        "bws_score": 4.9,   # [UNVERIFIED] See UNVERIFIED_ASSUMPTIONS
        "C_alt": 5.00,      # [UNVERIFIED] See UNVERIFIED_ASSUMPTIONS
        "P_d": 0.25,        # [UNVERIFIED] See UNVERIFIED_ASSUMPTIONS
        "D_days": 60,       # [UNVERIFIED] See UNVERIFIED_ASSUMPTIONS
        "r_resiliency": 0.50,  # [UNVERIFIED] See UNVERIFIED_ASSUMPTIONS

        # [VERIFIED] VERIFIED: Escondida revenue
        # Source: Wikipedia/BHP Annual Report: Escondida produces ~1M+ tonnes copper/year
        #         Escondida contributes 2.5% of Chile's GDP
        #         Copper price ~$9,000/tonne (2024 average)
        #         Revenue ~$9B/year -> ~$24.7M/day
        "Rev_daily": 25_000_000,

        # [VERIFIED] VERIFIED: Escondida water consumption
        # Source: LG Water Solutions: "producing 216,000 cubic meters (57 million gallons)
        #         of fresh water daily" (desalination plant capacity)
        # Operational consumption estimated ~180,000 m3/day average utilization
        # 180,000 x 365 = 65,700,000 m3/year
        "Q_annual": 65_700_000,  # [UNVERIFIED] See UNVERIFIED_ASSUMPTIONS (capacity vs actual use)

        "SP_regulatory": 1.50,  # [UNVERIFIED] See UNVERIFIED_ASSUMPTIONS

        # ADDITIONAL DATA -- BHP environmental penalty (not used in SP calculation directly,
        # but cited in thesis discussion to illustrate implicit shadow pricing):
        # - $81-93M environmental fine for Punta Negra salt flat damage (mining.com, 2021)
        # - $3.43B desalination plant investment (BHP, 2018)
        # - Ceased all freshwater extraction from Salar de Punta Negra and Salar de Atacama
        # - $8M+ compensation ordered by First Environmental Court of Antofagasta (2024)
        # - Production at risk: Escondida down 16.5% to 85,700 tonnes during water disputes
        # These figures demonstrate that BHP implicitly applied shadow pricing by investing
        # $3.43B in desalination rather than continuing $0.80/m? groundwater extraction.
    },
}


# =============================================================================
# SENSITIVITY ANALYSIS PARAMETERS
# =============================================================================
DISCOUNT_RATES = [0.04, 0.07, 0.10, 0.12]
PREMIUM_LEVELS = ["low", "mid", "high"]
PROJECT_LIFE_YEARS = 20  # Standard assumption per Section 3.3


# =============================================================================
# SECTION 2: SHADOW PRICE CALCULATION
# =============================================================================

def calculate_shadow_price(params):
    """
    Calculate location-specific shadow price per Section 3.1.
    SP = p_utility + SP_scarcity + SP_disruption + SP_regulatory
    (SP_externality deliberately excluded -- conservative lower bound)
    """
    p_utility = params["p_utility"]
    f_stress = get_f_stress(params["bws_score"])
    SP_scarcity = params["C_alt"] * f_stress

    # NOTE ON LINEAR DISRUPTION (responding to Gemini review):
    # SP_disruption scales linearly with D_days. For long durations (BHP: 60 days),
    # this may overestimate losses if mitigation strategies (trucking, reduced throughput)
    # reduce marginal daily losses after week 1. Sjostrand et al.'s resiliency factor r
    # partially captures this (it's a time-integrated average), but the r values used here
    # are point estimates at specific durations, not time-varying functions.
    # This is acknowledged as a limitation in the thesis text (Section 3.1.3).
    SP_disruption = (
        params["P_d"]
        * params["D_days"]
        * (1 - params["r_resiliency"])
        * params["Rev_daily"]
        / params["Q_annual"]
    )

    SP_regulatory = params["SP_regulatory"]
    SP_total = p_utility + SP_scarcity + SP_disruption + SP_regulatory

    return {
        "p_utility": p_utility,
        "f_stress": f_stress,
        "SP_scarcity": SP_scarcity,
        "SP_disruption": SP_disruption,
        "SP_regulatory": SP_regulatory,
        "SP_total": SP_total,
    }


# =============================================================================
# SECTION 3: LCOW CALCULATION
# =============================================================================

def get_lcow_industrial(tech_data, tier, premium_level="mid"):
    """
    Get industrial LCOW = base LCOW x industrial cost premium.
    tech_data: dictionary for a specific technology from TECHNOLOGIES
    """
    base_lcow = tech_data["tiers"][tier]["lcow_base"]
    prem_low, prem_mid, prem_high = tech_data["premium_range"]
    multipliers = {"low": prem_low, "mid": prem_mid, "high": prem_high}
    return base_lcow * multipliers[premium_level]


def recalculate_lcow_at_discount_rate(tech_data, tier, discount_rate, premium_level="mid"):
    """
    Recalculate LCOW at a different discount rate using CRF adjustment.
    This avoids the rounding issue flagged in the Gemini review by using
    the component data (CAPEX, OPEX) directly rather than back-calculating.

    CRF = i(1+i)^n / ((1+i)^n - 1)
    Total annualized cost = CAPEX x CRF + annual_O&M
    LCOW = total_ann / annual_volume x premium
    """
    n = PROJECT_LIFE_YEARS
    crf = (discount_rate * (1 + discount_rate)**n) / ((1 + discount_rate)**n - 1)

    tier_data = tech_data["tiers"][tier]

    # Calculate annual volume from base data (avoiding rounding propagation)
    # Use EPA's base CRF (7%) to derive the implicit annual volume
    crf_base = (0.07 * 1.07**n) / (1.07**n - 1)
    # annual_vol = (CAPEX x CRF_base + OPEX) / LCOW_base
    # But to avoid rounding: use total_ann / lcow_base directly
    annual_vol = tier_data["total_ann"] / tier_data["lcow_base"]

    new_total_ann = tier_data["capex"] * crf + tier_data["annual_om"]
    new_lcow_base = new_total_ann / annual_vol

    prem_low, prem_mid, prem_high = tech_data["premium_range"]
    multipliers = {"low": prem_low, "mid": prem_mid, "high": prem_high}
    return new_lcow_base * multipliers[premium_level]


# =============================================================================
# SECTION 4: BANKABILITY ASSESSMENT
# =============================================================================

def assess_bankability(sp_total, p_utility, lcow):
    """Binary bankability verdict per Section 3.3."""
    bankable_at_tariff = p_utility > lcow
    bankable_at_shadow = sp_total > lcow
    flip = (not bankable_at_tariff) and bankable_at_shadow
    return {
        "bankable_at_tariff": bankable_at_tariff,
        "bankable_at_shadow": bankable_at_shadow,
        "bankability_flip": flip,
    }


# =============================================================================
# SECTION 5: RUN ANALYSIS
# =============================================================================

def run_full_analysis():
    """Run IWBI calculations for all case studies."""

    print("=" * 90)
    print("INDUSTRIAL WATER BANKABILITY INDEX (IWBI) - SHADOW PRICE RESULTS")
    print("=" * 90)

    sp_results = {}
    for loc_name, params in CASE_STUDIES.items():
        sp = calculate_shadow_price(params)
        sp_results[loc_name] = sp

        print(f"\n{'-' * 70}")
        print(f"  {loc_name} ({params['sector']})")
        print(f"  {params['description']}")
        print(f"{'-' * 70}")
        print(f"  BWS Score:        {params['bws_score']:.1f}  ->  f_stress = {sp['f_stress']:.2f}")
        print(f"  Utility Tariff:   ${sp['p_utility']:.2f}/m3")
        print(f"  SP_scarcity:      ${sp['SP_scarcity']:.2f}/m3  (C_alt=${params['C_alt']:.2f} x f_stress={sp['f_stress']:.2f})")
        print(f"  SP_disruption:    ${sp['SP_disruption']:.2f}/m3  (P(d)={params['P_d']:.2f}, D={params['D_days']}d, r={params['r_resiliency']:.2f})")
        print(f"  SP_regulatory:    ${sp['SP_regulatory']:.2f}/m3")
        print(f"  --------------------------------")
        print(f"  SHADOW PRICE:     ${sp['SP_total']:.2f}/m3")
        print(f"  Shadow/Tariff:    {sp['SP_total']/sp['p_utility']:.1f}x")

    # --- Bankability matrix ---
    print("\n\n" + "=" * 90)
    print("BANKABILITY MATRIX - Shadow Price vs LCOW (mid-premium, large tier)")
    print("=" * 90)

    matrix_rows = []
    for loc_name in CASE_STUDIES:
        sp = sp_results[loc_name]
        for tech_name, tech_data in TECHNOLOGIES.items():
            lcow = get_lcow_industrial(tech_data, "large", "mid")
            result = assess_bankability(sp["SP_total"], sp["p_utility"], lcow)
            matrix_rows.append({
                "Location": loc_name,
                "Technology": tech_name,
                "SP ($/m3)": round(sp["SP_total"], 2),
                "Tariff ($/m3)": round(sp["p_utility"], 2),
                "LCOW_ind ($/m3)": round(lcow, 2),
                "@ Tariff": "BANKABLE" if result["bankable_at_tariff"] else "Unbankable",
                "@ Shadow": "BANKABLE" if result["bankable_at_shadow"] else "Unbankable",
                "FLIP?": "YES" if result["bankability_flip"] else "",
            })

    df_matrix = pd.DataFrame(matrix_rows)
    print("\n" + df_matrix.to_string(index=False))

    # --- Full matrix across all tiers and premium levels ---
    detail_rows = []
    for loc_name in CASE_STUDIES:
        sp = sp_results[loc_name]
        for tech_name, tech_data in TECHNOLOGIES.items():
            for tier in ["small", "medium", "large"]:
                for prem in PREMIUM_LEVELS:
                    lcow = get_lcow_industrial(tech_data, tier, prem)
                    result = assess_bankability(sp["SP_total"], sp["p_utility"], lcow)
                    detail_rows.append({
                        "Location": loc_name, "Tech": tech_name, "Tier": tier,
                        "Premium": prem, "LCOW_ind": round(lcow, 2),
                        "SP": round(sp["SP_total"], 2), "Tariff": round(sp["p_utility"], 2),
                        "Bankable@Tariff": result["bankable_at_tariff"],
                        "Bankable@Shadow": result["bankable_at_shadow"],
                        "Flip": result["bankability_flip"],
                    })
    df_detail = pd.DataFrame(detail_rows)

    print("\n\nBankability Flip Summary (all tech x tier x premium):")
    for loc_name in CASE_STUDIES:
        subset = df_detail[df_detail["Location"] == loc_name]
        n = len(subset)
        print(f"\n  {loc_name}:")
        print(f"    Bankable at tariff:       {subset['Bankable@Tariff'].sum()}/{n}")
        print(f"    Bankable at shadow price: {subset['Bankable@Shadow'].sum()}/{n}")
        print(f"    Bankability FLIPS:        {subset['Flip'].sum()}/{n}")

    # --- Sensitivity analysis ---
    print("\n\n" + "=" * 90)
    print("SENSITIVITY ANALYSIS")
    print("=" * 90)

    print("\n--- Sensitivity to f_stress (+/-1 BWS tier) ---")
    for loc_name, params in CASE_STUDIES.items():
        bws = params["bws_score"]
        for delta_name, delta in [("-1 tier", -1.0), ("base", 0), ("+1 tier", +1.0)]:
            shifted_bws = max(0.0, min(5.0, bws + delta))
            shifted_f = get_f_stress(shifted_bws)
            sp_base = sp_results[loc_name]
            shifted_sp = sp_base["p_utility"] + params["C_alt"] * shifted_f + sp_base["SP_disruption"] + sp_base["SP_regulatory"]
            n_bankable = sum(
                1 for tn, td in TECHNOLOGIES.items()
                if shifted_sp > get_lcow_industrial(td, "large", "mid")
            )
            print(f"  {loc_name:25s} | BWS {shifted_bws:.1f} (f={shifted_f:.2f}) -> SP=${shifted_sp:.2f}/m3 | "
                  f"{n_bankable}/4 techs bankable [large/mid]  [{delta_name}]")

    print("\n--- Sensitivity to Discount Rate (CRF-adjusted LCOW) ---")
    for loc_name in CASE_STUDIES:
        sp = sp_results[loc_name]
        print(f"\n  {loc_name} (SP = ${sp['SP_total']:.2f}/m3):")
        for dr in DISCOUNT_RATES:
            tech_results = []
            for tech_name, tech_data in TECHNOLOGIES.items():
                new_lcow = recalculate_lcow_at_discount_rate(tech_data, "large", dr, "mid")
                bankable = "+" if sp["SP_total"] > new_lcow else "-"
                tech_results.append(f"{tech_name}=${new_lcow:.2f}{bankable}")
            print(f"    DR={dr*100:.0f}%: {' | '.join(tech_results)}")

    print("\n--- Sensitivity to Industrial Cost Premium (large tier) ---")
    for loc_name in CASE_STUDIES:
        sp = sp_results[loc_name]
        print(f"\n  {loc_name} (SP = ${sp['SP_total']:.2f}/m3):")
        for prem_level in PREMIUM_LEVELS:
            tech_results = []
            for tech_name, tech_data in TECHNOLOGIES.items():
                lcow = get_lcow_industrial(tech_data, "large", prem_level)
                bankable = "+" if sp["SP_total"] > lcow else "-"
                tech_results.append(f"{tech_name}=${lcow:.2f}{bankable}")
            print(f"    {prem_level:4s}: {' | '.join(tech_results)}")

    return sp_results, df_detail


# =============================================================================
# SECTION 6: VISUALIZATION
# =============================================================================

def create_visualizations(sp_results):
    """Generate thesis-quality visualizations."""

    # --- Figure 1: SP vs LCOW by location ---
    fig1, axes = plt.subplots(1, 3, figsize=(20, 8), sharey=False)
    fig1.suptitle("Industrial Water Bankability Index - Shadow Price vs LCOW by Location",
                  fontsize=14, fontweight='bold', y=1.02)

    tier_markers = {"small": "^", "medium": "s", "large": "o"}

    for idx, (loc_name, ax) in enumerate(zip(CASE_STUDIES.keys(), axes)):
        sp = sp_results[loc_name]
        max_y = max(sp["SP_total"] * 1.3, 15)

        ax.axhline(y=sp["SP_total"], color='red', linewidth=2, linestyle='-',
                   label=f'Shadow Price (${sp["SP_total"]:.2f}/m3)')
        ax.axhline(y=sp["p_utility"], color='blue', linewidth=2, linestyle='--',
                   label=f'Utility Tariff (${sp["p_utility"]:.2f}/m3)')
        ax.axhspan(sp["p_utility"], sp["SP_total"], alpha=0.10, color='green')

        x_positions = {"GAC": 0, "RO/NF": 1, "UV/AOP": 2, "IX-PFAS": 3}
        tier_offsets = {"small": -0.2, "medium": 0, "large": 0.2}

        for tech_name, tech_data in TECHNOLOGIES.items():
            for tier in ["small", "medium", "large"]:
                lcow = get_lcow_industrial(tech_data, tier, "mid")
                x = x_positions[tech_name] + tier_offsets[tier]
                result = assess_bankability(sp["SP_total"], sp["p_utility"], lcow)

                if result["bankability_flip"]:
                    facecolor, edgecolor = 'green', 'green'
                elif result["bankable_at_tariff"]:
                    facecolor, edgecolor = 'blue', 'blue'
                else:
                    facecolor, edgecolor = 'none', 'red'

                ax.scatter(x, lcow, marker=tier_markers[tier], s=100,
                          edgecolors=edgecolor, facecolors=facecolor, alpha=0.8,
                          linewidths=1.5, zorder=5)

        ax.set_xticks(range(4))
        ax.set_xticklabels(list(TECHNOLOGIES.keys()), fontsize=9)
        ax.set_title(f"{loc_name}\n({CASE_STUDIES[loc_name]['sector']})", fontsize=11, fontweight='bold')
        ax.set_ylabel("$/m3" if idx == 0 else "")
        ax.set_ylim(0, max_y)
        ax.grid(True, alpha=0.3)

        components_text = (
            f"Tariff: ${sp['p_utility']:.2f}\n"
            f"Scarcity: +${sp['SP_scarcity']:.2f}\n"
            f"Disruption: +${sp['SP_disruption']:.2f}\n"
            f"Regulatory: +${sp['SP_regulatory']:.2f}\n"
            f"Total SP: ${sp['SP_total']:.2f}"
        )
        ax.text(0.98, 0.98, components_text, transform=ax.transAxes,
                fontsize=7, verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8),
                fontfamily='monospace')

    legend_elements = [
        Line2D([0], [0], color='red', linewidth=2, label='Shadow Price'),
        Line2D([0], [0], color='blue', linewidth=2, linestyle='--', label='Utility Tariff'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='green', markersize=10,
               markeredgecolor='green', label='FLIP: bankable at SP only'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', markersize=10,
               markeredgecolor='blue', label='Bankable at tariff'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='none', markersize=10,
               markeredgecolor='red', label='Unbankable'),
        Line2D([0], [0], marker='^', color='grey', markersize=8, linestyle='None', label='Small tier'),
        Line2D([0], [0], marker='s', color='grey', markersize=8, linestyle='None', label='Medium tier'),
        Line2D([0], [0], marker='o', color='grey', markersize=8, linestyle='None', label='Large tier'),
    ]
    fig1.legend(handles=legend_elements, loc='lower center', ncol=4, fontsize=9,
                bbox_to_anchor=(0.5, -0.08))
    plt.tight_layout()
    fig1.savefig(os.path.join(OUTPUT_DIR, "iwbi_bankability_matrix.png"), dpi=300, bbox_inches='tight')
    plt.close(fig1)
    print("\n[Saved: outputs/iwbi_bankability_matrix.png]")

    # --- Figure 2: Bankability Frontier ---
    colors_tech = {"GAC": "#2196F3", "RO/NF": "#FF5722", "UV/AOP": "#9C27B0", "IX-PFAS": "#4CAF50"}
    loc_colors = {"TSMC Arizona": "#E53935", "Carlsberg Denmark": "#1E88E5", "BHP Escondida Chile": "#43A047"}

    fig2, ax2 = plt.subplots(figsize=(12, 7))
    ax2.set_title("Bankability Frontier: Shadow Price Threshold by Technology\n"
                   "(Large tier, mid industrial premium)", fontsize=12, fontweight='bold')

    techs = list(TECHNOLOGIES.keys())
    y_pos = np.arange(len(techs))
    lcow_values = [get_lcow_industrial(TECHNOLOGIES[t], "large", "mid") for t in techs]
    lcow_low = [get_lcow_industrial(TECHNOLOGIES[t], "large", "low") for t in techs]
    lcow_high = [get_lcow_industrial(TECHNOLOGIES[t], "large", "high") for t in techs]
    errors = [[lcow_values[i] - lcow_low[i] for i in range(len(techs))],
              [lcow_high[i] - lcow_values[i] for i in range(len(techs))]]

    ax2.barh(y_pos, lcow_values, xerr=errors, height=0.4,
             color=[colors_tech[t] for t in techs], alpha=0.7, capsize=5,
             edgecolor='black', linewidth=0.5)

    for loc_name, sp in sp_results.items():
        ax2.axvline(x=sp["SP_total"], color=loc_colors[loc_name], linewidth=2,
                    linestyle='-', label=f'{loc_name}: SP=${sp["SP_total"]:.2f}/m3')
        ax2.axvline(x=sp["p_utility"], color=loc_colors[loc_name], linewidth=1,
                    linestyle=':', alpha=0.5, label=f'{loc_name}: Tariff=${sp["p_utility"]:.2f}/m3')

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(techs, fontsize=11)
    ax2.set_xlabel("$/m3", fontsize=11)
    ax2.set_xlim(0, max(sp["SP_total"] for sp in sp_results.values()) * 1.2)
    ax2.legend(loc='lower right', fontsize=8)
    ax2.grid(True, axis='x', alpha=0.3)
    ax2.text(0.02, 0.98, "Bar = LCOW at mid industrial premium (large tier)\n"
             "Error bars = low-high premium range\n"
             "Solid vertical = Shadow Price | Dotted = Utility Tariff\n"
             "Investment bankable when SP line is RIGHT of the bar",
             transform=ax2.transAxes, fontsize=8, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    plt.tight_layout()
    fig2.savefig(os.path.join(OUTPUT_DIR, "iwbi_bankability_frontier.png"), dpi=300, bbox_inches='tight')
    plt.close(fig2)
    print("[Saved: outputs/iwbi_bankability_frontier.png]")

    # --- Figure 3: Shadow Price Decomposition ---
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    ax3.set_title("Shadow Price Decomposition by Location", fontsize=12, fontweight='bold')

    locations = list(CASE_STUDIES.keys())
    x = np.arange(len(locations))
    width = 0.5
    bottoms = np.zeros(len(locations))

    components = [
        ("Utility Tariff", [sp_results[l]["p_utility"] for l in locations], "#90CAF9"),
        ("SP_scarcity", [sp_results[l]["SP_scarcity"] for l in locations], "#FFAB91"),
        ("SP_disruption", [sp_results[l]["SP_disruption"] for l in locations], "#CE93D8"),
        ("SP_regulatory", [sp_results[l]["SP_regulatory"] for l in locations], "#A5D6A7"),
    ]

    for label, values, color in components:
        ax3.bar(x, values, width, bottom=bottoms, label=label, color=color, edgecolor='white')
        for i, v in enumerate(values):
            if v > 0.3:
                ax3.text(i, bottoms[i] + v/2, f'${v:.2f}', ha='center', va='center', fontsize=8)
        bottoms += values

    for i, loc in enumerate(locations):
        total = sp_results[loc]["SP_total"]
        ax3.text(i, total + 0.2, f'${total:.2f}', ha='center', va='bottom', fontweight='bold', fontsize=10)

    ax3.set_xticks(x)
    ax3.set_xticklabels([f"{l}\n({CASE_STUDIES[l]['sector']})" for l in locations], fontsize=9)
    ax3.set_ylabel("$/m3", fontsize=11)
    ax3.legend(loc='upper left', fontsize=9)
    ax3.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    fig3.savefig(os.path.join(OUTPUT_DIR, "iwbi_shadow_price_decomposition.png"), dpi=300, bbox_inches='tight')
    plt.close(fig3)
    print("[Saved: outputs/iwbi_shadow_price_decomposition.png]")


# =============================================================================
# SECTION 7: EXPORT
# =============================================================================

def export_thesis_tables(sp_results):
    """Export CSV tables for thesis inclusion."""
    rows = []
    for loc, sp in sp_results.items():
        params = CASE_STUDIES[loc]
        rows.append({
            "Location": loc, "Sector": params["sector"],
            "BWS Score": params["bws_score"], "f_stress": sp["f_stress"],
            "p_utility ($/m3)": round(sp["p_utility"], 2),
            "SP_scarcity ($/m3)": round(sp["SP_scarcity"], 2),
            "SP_disruption ($/m3)": round(sp["SP_disruption"], 2),
            "SP_regulatory ($/m3)": round(sp["SP_regulatory"], 2),
            "SP_total ($/m3)": round(sp["SP_total"], 2),
            "Shadow/Tariff Ratio": round(sp["SP_total"] / sp["p_utility"], 1),
        })
    pd.DataFrame(rows).to_csv(os.path.join(OUTPUT_DIR, "iwbi_shadow_prices.csv"), index=False)

    rows2 = []
    for loc in CASE_STUDIES:
        sp = sp_results[loc]
        for tech_name, tech_data in TECHNOLOGIES.items():
            for prem in PREMIUM_LEVELS:
                lcow = get_lcow_industrial(tech_data, "large", prem)
                result = assess_bankability(sp["SP_total"], sp["p_utility"], lcow)
                rows2.append({
                    "Location": loc, "Technology": tech_name, "Premium": prem,
                    "LCOW_industrial ($/m3)": round(lcow, 2),
                    "SP_total ($/m3)": round(sp["SP_total"], 2),
                    "Bankable_Tariff": result["bankable_at_tariff"],
                    "Bankable_Shadow": result["bankable_at_shadow"],
                    "Flip": result["bankability_flip"],
                })
    pd.DataFrame(rows2).to_csv(os.path.join(OUTPUT_DIR, "iwbi_bankability_results.csv"), index=False)
    print("[Saved: outputs/iwbi_shadow_prices.csv, iwbi_bankability_results.csv]")


def print_placeholder_summary():
    """Print summary of all unverified assumptions for pre-submission review."""
    print("\n" + "=" * 90)
    print("UNVERIFIED ASSUMPTIONS - REVIEW BEFORE THESIS SUBMISSION")
    print("=" * 90)
    for key, info in UNVERIFIED_ASSUMPTIONS.items():
        print(f"\n  {info['status']} {key}: {info['value']}")
        print(f"     {info['note'][:120]}...")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    sp_results, df_detail = run_full_analysis()
    create_visualizations(sp_results)
    export_thesis_tables(sp_results)
    print_placeholder_summary()

    print("\n" + "=" * 90)
    print(f"DONE. All results saved to: {OUTPUT_DIR}")
    print("=" * 90)
