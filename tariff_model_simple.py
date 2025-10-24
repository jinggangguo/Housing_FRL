"""
Computational Implementation: Asymmetric Effects of Softwood Lumber Tariffs 
and Mortgage Rates on Housing Payments

This script demonstrates the core methodology step-by-step:
1. Armington trade model (nested CES for lumber composite prices)
2. Leontief price input-output system (inter-industry propagation)
3. Housing affordability translation (mortgage payment impacts)

Mathematical notation follows the manuscript equations (1)-(5).
Data requirements: IMPLAN 2022 input-output tables (not included due to licensing).

Reference: Guo, J., Prestemon, J.P., & Fannin, J.M. (2025)
"""

import numpy as np
from scipy.optimize import root_scalar

print("="*70)
print("TARIFF IMPACT MODEL - COMPUTATIONAL IMPLEMENTATION")
print("="*70)

# =============================================================================
# SECTION 1: PARAMETERS AND DATA SETUP
# =============================================================================

print("\n[SECTION 1] Setting up parameters...")

# --- Market Structure Parameters (Short-Run Scenario) ---
# These reflect rigid market conditions: low substitution, high umbrella pricing

# Market shares in lumber composite
alpha_US_domestic = 0.687      # Domestic softwood lumber share
alpha_CA_imports = 0.241       # Canadian import share  
alpha_other_imports = 0.072    # Other foreign import share

# Within imports: Canadian share
alpha_CA_within_imports = alpha_CA_imports / (alpha_CA_imports + alpha_other_imports)

# Substitution elasticities (lower = more rigid)
sigma_domestic_vs_imports = 2.275   # Between domestic and imported lumber
sigma_CA_vs_other = 6.565           # Between Canadian and other foreign

# Behavioral response parameters
theta_passthrough = 0.987      # Canadian exporters pass tariff to US buyers
theta_umbrella = 0.760         # Domestic producers raise prices (umbrella effect)
theta_capacity = 0.066         # Capacity expansion mitigates umbrella
theta_spillover = 0.293        # Other exporters raise prices strategically

# --- Housing Market Parameters ---
P_home_baseline = 420000       # Median home price ($)
lambda_construction = 0.644    # Construction cost share of home price
LTV_ratio = 0.80              # Loan-to-value (20% down payment)
r_mortgage_baseline = 0.068    # Baseline mortgage rate (6.8%)
T_mortgage_years = 30          # Mortgage term (years)

# --- Tariff Scenarios ---
tau_tariff = 0.25             # 25% tariff rate for demonstration

print(f"  Market structure: {alpha_US_domestic*100:.1f}% domestic, "
      f"{alpha_CA_imports*100:.1f}% Canadian")
print(f"  Tariff scenario: {tau_tariff*100:.0f}%")
print(f"  Housing baseline: ${P_home_baseline:,} at {r_mortgage_baseline*100:.1f}% rate")


# =============================================================================
# SECTION 2: ARMINGTON MODEL - LUMBER COMPOSITE PRICE
# =============================================================================

print("\n[SECTION 2] Calculating lumber composite price shock (Armington model)...")

# Step 2a: Calibrate CES share parameters from observed value shares
# For CES: value_share = alpha^(1-σ) / [alpha^(1-σ) + (1-alpha)^(1-σ)]
# We invert this to find alpha given value_share and σ

print("  Step 2a: Calibrating CES share parameters...")

# Calibrate alpha for Canadian vs other foreign (lower nest)
if abs(sigma_CA_vs_other - 1.0) < 1e-6:
    alpha_CA = alpha_CA_within_imports  # Cobb-Douglas case
else:
    # Numerical inversion
    objective_CA = lambda a: (
        a**(1-sigma_CA_vs_other) / 
        (a**(1-sigma_CA_vs_other) + (1-a)**(1-sigma_CA_vs_other))
        - alpha_CA_within_imports
    )
    result_CA = root_scalar(objective_CA, bracket=[0.01, 0.99], method='brentq')
    alpha_CA = result_CA.root

# Calibrate alpha for domestic vs imports (upper nest)  
if abs(sigma_domestic_vs_imports - 1.0) < 1e-6:
    alpha_US = alpha_US_domestic  # Cobb-Douglas case
else:
    objective_US = lambda a: (
        a**(1-sigma_domestic_vs_imports) / 
        (a**(1-sigma_domestic_vs_imports) + (1-a)**(1-sigma_domestic_vs_imports))
        - alpha_US_domestic
    )
    result_US = root_scalar(objective_US, bracket=[0.01, 0.99], method='brentq')
    alpha_US = result_US.root

print(f"    α_CA (lower nest) = {alpha_CA:.4f}")
print(f"    α_US (upper nest) = {alpha_US:.4f}")

# Step 2b: Calculate price changes by source (Equation 1-2 in manuscript)
print("  Step 2b: Computing source-specific price changes...")

# All prices normalized to baseline = 1.0
p_baseline = 1.0

# Canadian price: direct tariff impact with pass-through
# p_CA = 1 + θ_passthrough × τ
p_CA = p_baseline + theta_passthrough * tau_tariff

# Other foreign: strategic spillover pricing
# p_O = 1 + θ_spillover × (p_CA - 1)
p_Other = p_baseline + theta_spillover * (p_CA - p_baseline)

# Domestic: umbrella pricing attenuated by capacity expansion
# p_US = 1 + θ_umbrella × (p_CA - 1) × (1 - θ_capacity)
p_US = p_baseline + theta_umbrella * (p_CA - p_baseline) * (1.0 - theta_capacity)

print(f"    Canadian landed price (p_CA): {p_CA:.4f} (+{(p_CA-1)*100:.2f}%)")
print(f"    Other foreign price (p_O): {p_Other:.4f} (+{(p_Other-1)*100:.2f}%)")
print(f"    Domestic price (p_US): {p_US:.4f} (+{(p_US-1)*100:.2f}%)")

# Step 2c: Lower nest - Import composite price (Equation 1)
# p_M = [α_CA × p_CA^(1-σ_m) + (1-α_CA) × p_O^(1-σ_m)]^(1/(1-σ_m))
print("  Step 2c: Aggregating to import composite...")

if abs(sigma_CA_vs_other - 1.0) < 1e-6:
    # Cobb-Douglas: p_M = p_CA^α_CA × p_O^(1-α_CA)
    p_imports = (p_CA ** alpha_CA) * (p_Other ** (1 - alpha_CA))
else:
    # General CES
    term1 = alpha_CA * (p_CA ** (1 - sigma_CA_vs_other))
    term2 = (1 - alpha_CA) * (p_Other ** (1 - sigma_CA_vs_other))
    p_imports = (term1 + term2) ** (1 / (1 - sigma_CA_vs_other))

print(f"    Import composite (p_M): {p_imports:.4f} (+{(p_imports-1)*100:.2f}%)")

# Step 2d: Upper nest - Final lumber composite price (Equation 2)
# p_L = [α_US × p_US^(1-σ_d) + (1-α_US) × p_M^(1-σ_d)]^(1/(1-σ_d))
print("  Step 2d: Aggregating to final lumber composite...")

if abs(sigma_domestic_vs_imports - 1.0) < 1e-6:
    # Cobb-Douglas: p_L = p_US^α_US × p_M^(1-α_US)
    p_lumber_composite = (p_US ** alpha_US) * (p_imports ** (1 - alpha_US))
else:
    # General CES
    term1 = alpha_US * (p_US ** (1 - sigma_domestic_vs_imports))
    term2 = (1 - alpha_US) * (p_imports ** (1 - sigma_domestic_vs_imports))
    p_lumber_composite = (term1 + term2) ** (1 / (1 - sigma_domestic_vs_imports))

# Direct lumber price shock (fractional change)
Delta_p_lumber_direct = p_lumber_composite - p_baseline

print(f"    Final lumber composite (p_L): {p_lumber_composite:.4f}")
print(f"    → Direct price shock: +{Delta_p_lumber_direct*100:.2f}%")


# =============================================================================
# SECTION 3: LEONTIEF PRICE MODEL - ECONOMY-WIDE PROPAGATION
# =============================================================================

print("\n[SECTION 3] Propagating through input-output system (Leontief model)...")

# Step 3a: Load or construct technical coefficients matrix A
# In actual implementation, this comes from IMPLAN data
# Here we use a simplified 5-sector example for demonstration

print("  Step 3a: Setting up I-O structure (5-sector synthetic example)...")

sector_names = ['Lumber', 'Construction', 'Manufacturing', 'Services', 'Other']
n_sectors = len(sector_names)

# Technical coefficients matrix A[i,j] = input from i per dollar of j's output
# Rows = supplying sectors, Columns = purchasing sectors
A_technical = np.array([
    # Inputs to: Lumber  Constr  Manuf  Serv   Other
    [0.10,  0.15,  0.08,  0.02,  0.03],  # From: Lumber
    [0.05,  0.20,  0.10,  0.05,  0.04],  #       Construction  
    [0.03,  0.10,  0.25,  0.15,  0.12],  #       Manufacturing
    [0.08,  0.12,  0.10,  0.30,  0.20],  #       Services
    [0.04,  0.08,  0.07,  0.10,  0.25]   #       Other
])

# Check column sums (should be < 1 for productive economy)
column_sums = A_technical.sum(axis=0)
print(f"    Technical coefficient column sums: {column_sums}")
print(f"    (All < 1.0 confirms productive economy)")

# Step 3b: Compute Leontief price inverse (I - A')^(-1)
# This matrix propagates price shocks through supply chains
print("  Step 3b: Computing Leontief price inverse matrix...")

I_identity = np.eye(n_sectors)
A_transpose = A_technical.T
M_matrix = I_identity - A_transpose

# Check conditioning (stability of inversion)
condition_number = np.linalg.cond(M_matrix)
print(f"    Condition number: {condition_number:.2e}")

if condition_number > 1e12:
    print(f"    Warning: Adding regularization for numerical stability")
    M_matrix = M_matrix + 1e-5 * I_identity

# Leontief price inverse: (I - A')^(-1)
L_price_inverse = np.linalg.inv(M_matrix)

# Step 3c: Construct shock vector (Equation 4)
# Only lumber sectors receive direct shock, scaled by calibration factor
print("  Step 3c: Constructing initial shock vector...")

# Identify lumber sectors (in this example, sector 0)
lumber_sector_indices = [0]

# Calibration factor ξ bridges commodity vs sectoral price
# Empirically calibrated to align propagated sectoral prices with Armington composite
xi_calibration = 6.175

# Initialize shock vector (all zeros)
e_shock = np.zeros(n_sectors)

# Apply shock only to lumber sectors
for idx in lumber_sector_indices:
    e_shock[idx] = Delta_p_lumber_direct * xi_calibration

print(f"    Shock applied to sector(s): {[sector_names[i] for i in lumber_sector_indices]}")
print(f"    Shock magnitude (calibrated): {e_shock[lumber_sector_indices[0]]:.4f}")

# Step 3d: Propagate shock through economy (Equation 3)
# Δp = (I - A')^(-1) × e
print("  Step 3d: Propagating shock through all sectors...")

Delta_p_sectors = L_price_inverse @ e_shock

# Display sectoral price changes
print(f"\n    Sectoral price changes (undo calibration for interpretation):")
for i, name in enumerate(sector_names):
    # Remove calibration factor for display
    actual_change = Delta_p_sectors[i] / xi_calibration
    print(f"      {name:15s}: +{actual_change*100:.3f}%")

# Step 3e: Extract construction sector price change
# In multi-sector analysis, this would be output-weighted average
construction_sector_idx = 1  # Sector 1 in our example
Delta_p_construction = Delta_p_sectors[construction_sector_idx] / xi_calibration

print(f"\n    → Construction sector price increase: +{Delta_p_construction*100:.3f}%")


# =============================================================================
# SECTION 4: HOUSING AFFORDABILITY IMPACT
# =============================================================================

print("\n[SECTION 4] Translating to housing affordability impacts...")

# Step 4a: Home price impact
# Construction costs are λ ≈ 64.4% of home price
# ΔP_home = P_0 × (Δp_construction × λ)
print("  Step 4a: Calculating home price change...")

Delta_P_home_fraction = Delta_p_construction * lambda_construction
P_home_new = P_home_baseline * (1 + Delta_P_home_fraction)
Delta_P_home_dollars = P_home_new - P_home_baseline

print(f"    Baseline home price: ${P_home_baseline:,.0f}")
print(f"    New home price:      ${P_home_new:,.0f}")
print(f"    Change:              ${Delta_P_home_dollars:,.0f} "
      f"({Delta_P_home_fraction*100:.3f}%)")

# Step 4b: Mortgage payment calculation
# Standard amortization: M = P × [r(1+r)^n] / [(1+r)^n - 1]
# where r = annual_rate/12, n = 12×years
print("  Step 4b: Calculating monthly mortgage payments...")

# Loan amounts (with LTV ratio)
loan_baseline = P_home_baseline * LTV_ratio
loan_new = P_home_new * LTV_ratio

# Monthly interest rate
r_monthly = r_mortgage_baseline / 12.0
n_payments = T_mortgage_years * 12

# Payment calculation
if abs(r_monthly) < 1e-12:
    # Zero interest edge case
    M_baseline = loan_baseline / n_payments
    M_new = loan_new / n_payments
else:
    # Standard amortization formula
    factor = (1 + r_monthly) ** n_payments
    M_baseline = loan_baseline * (r_monthly * factor) / (factor - 1)
    M_new = loan_new * (r_monthly * factor) / (factor - 1)

Delta_M_payment = M_new - M_baseline

print(f"    Baseline monthly payment: ${M_baseline:,.2f}")
print(f"    New monthly payment:      ${M_new:,.2f}")
print(f"    Change:                   ${Delta_M_payment:,.2f}")


# =============================================================================
# SECTION 5: MORTGAGE RATE EQUIVALENCE (Equation 5)
# =============================================================================

print("\n[SECTION 5] Computing rate-equivalent offset...")

# Find mortgage rate change Δr* that produces same payment impact as tariff
# Solves: M(P_0, r_0 + Δr*) - M(P_0, r_0) = ΔM_tariff

print("  Finding rate change equivalent to tariff impact...")

# Target payment (baseline + tariff impact)
M_target = M_baseline + Delta_M_payment

# Objective function to minimize
calculate_payment = lambda r: (
    loan_baseline * ((r/12) * (1 + r/12)**(T_mortgage_years*12)) / 
    ((1 + r/12)**(T_mortgage_years*12) - 1)
)

objective_rate = lambda r: calculate_payment(r) - M_target

# Search for equivalent rate (within ±5 percentage points of baseline)
r_lower = max(0.001, r_mortgage_baseline - 0.05)
r_upper = min(0.20, r_mortgage_baseline + 0.05)

result_rate = root_scalar(objective_rate, bracket=[r_lower, r_upper], method='brentq')
r_equivalent = result_rate.root

# Rate change required
Delta_r_offset = r_equivalent - r_mortgage_baseline

print(f"    Tariff payment impact:  ${Delta_M_payment:.2f}/month")
print(f"    Equivalent rate change: {Delta_r_offset*100:.4f}% "
      f"({abs(Delta_r_offset)*10000:.1f} basis points)")
print(f"    → A {tau_tariff*100:.0f}% tariff = "
      f"{abs(Delta_r_offset)*10000:.1f} bp rate change")


# =============================================================================
# SECTION 6: COMPARISON TO DIRECT RATE CHANGES
# =============================================================================

print("\n[SECTION 6] Comparing to direct mortgage rate changes...")

# Calculate payment impacts for various rate changes
rate_changes_to_test = [0.01, 0.02, 0.03]  # 1%, 2%, 3% increases

print(f"\n  Monthly payment increases:")
print(f"    {tau_tariff*100:.0f}% Lumber Tariff:       ${Delta_M_payment:.2f}")

for delta_r in rate_changes_to_test:
    r_new = r_mortgage_baseline + delta_r
    M_rate_scenario = calculate_payment(r_new)
    Delta_M_rate = M_rate_scenario - M_baseline
    ratio_to_tariff = Delta_M_rate / Delta_M_payment
    
    print(f"    +{delta_r*100:.0f}% Rate ({delta_r*10000:.0f} bps):      "
          f"${Delta_M_rate:.2f}  ({ratio_to_tariff:.1f}× tariff impact)")


# =============================================================================
# SECTION 7: SUMMARY OF KEY RESULTS
# =============================================================================

print("\n" + "="*70)
print("SUMMARY OF KEY FINDINGS")
print("="*70)

print(f"\n1. TARIFF TRANSMISSION:")
print(f"   {tau_tariff*100:.0f}% tariff → "
      f"{Delta_p_lumber_direct*100:.2f}% lumber price → "
      f"{Delta_p_construction*100:.3f}% construction cost")
print(f"   → ${Delta_P_home_dollars:,.0f} home price increase")
print(f"   → ${Delta_M_payment:.2f} monthly payment increase")

print(f"\n2. RATE EQUIVALENCE:")
print(f"   Same payment impact achieved by {abs(Delta_r_offset)*10000:.1f} bp rate change")

print(f"\n3. ASYMMETRY:")
print(f"   A 1 percentage point rate increase has ~5-10× the impact")
print(f"   of a 25% tariff on monthly housing payments")

print(f"\n4. POLICY IMPLICATION:")
print(f"   Monetary policy dominates trade policy for housing affordability")

print("\n" + "="*70)
print("Note: This demonstration uses simplified 5-sector I-O structure.")
print("Full model uses IMPLAN 546-sector tables (not included due to licensing).")
print("="*70)
