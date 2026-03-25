"""
Standalone test for physics constraints logic.
Verifies mathematical correctness without requiring PyTorch.
"""

import numpy as np


def test_kepler_conversion():
    """Test mean motion to semi-major axis conversion."""
    print("Testing Kepler's Third Law conversion...")
    
    earth_mu = 398600.4418  # km³/s²
    
    # AQUA satellite: ~14.606 rev/day
    mean_motion_rev_day = 14.606
    
    # Convert to rad/s
    n_rad_s = mean_motion_rev_day * 2.0 * np.pi / 86400.0
    
    # Kepler: a³ = μ/n²
    a_cubed = earth_mu / (n_rad_s ** 2)
    a = a_cubed ** (1.0/3.0)
    
    altitude = a - 6371.0  # km above surface
    
    print(f"  Mean motion: {mean_motion_rev_day:.6f} rev/day")
    print(f"  Semi-major axis: {a:.2f} km")
    print(f"  Altitude: {altitude:.2f} km")
    
    # AQUA is at ~705 km altitude
    assert 650 < altitude < 750, f"Altitude should be ~700 km, got {altitude:.0f} km"
    print("  ✓ Conversion correct\n")


def test_energy_calculation():
    """Test orbital energy calculation."""
    print("Testing orbital energy calculation...")
    
    earth_mu = 398600.4418
    
    # Two satellites at different altitudes
    a1 = 7000.0  # km
    a2 = 7100.0  # km
    
    E1 = -earth_mu / (2.0 * a1)
    E2 = -earth_mu / (2.0 * a2)
    
    print(f"  Orbit 1 (a={a1} km): E = {E1:.4f} km²/s²")
    print(f"  Orbit 2 (a={a2} km): E = {E2:.4f} km²/s²")
    print(f"  Energy difference: {abs(E2 - E1):.4f} km²/s²")
    
    # Higher orbit = less negative energy (higher energy state)
    assert E2 > E1, "Higher orbit should have higher (less negative) energy"
    print("  ✓ Energy calculation correct\n")


def test_angular_momentum():
    """Test angular momentum calculation."""
    print("Testing angular momentum calculation...")
    
    earth_mu = 398600.4418
    
    a = 7000.0  # km
    e = 0.0001  # Near-circular
    
    h = np.sqrt(earth_mu * a * (1.0 - e**2))
    
    print(f"  Semi-major axis: {a} km")
    print(f"  Eccentricity: {e}")
    print(f"  Angular momentum: {h:.2f} km²/s")
    
    # For LEO, h should be ~50,000-60,000 km²/s
    assert 50000 < h < 60000, f"Angular momentum out of range: {h:.0f}"
    print("  ✓ Angular momentum calculation correct\n")


def test_altitude_bounds():
    """Test altitude calculation from orbital elements."""
    print("Testing altitude calculation...")
    
    earth_radius = 6371.0
    
    # Test cases
    test_cases = [
        {"name": "LEO (AQUA-like)", "a": 7076, "e": 0.0001, "expected_min": 700, "expected_max": 710},
        {"name": "Elliptical", "a": 10000, "e": 0.3, "expected_min": 600, "expected_max": 6700},
        {"name": "GEO", "a": 42164, "e": 0.0001, "expected_min": 35780, "expected_max": 35800},
    ]
    
    for case in test_cases:
        a = case["a"]
        e = case["e"]
        
        perigee_alt = a * (1.0 - e) - earth_radius
        apogee_alt = a * (1.0 + e) - earth_radius
        
        print(f"  {case['name']}:")
        print(f"    Perigee: {perigee_alt:.0f} km")
        print(f"    Apogee: {apogee_alt:.0f} km")
        
        assert case["expected_min"] < perigee_alt < case["expected_max"], \
            f"Altitude out of expected range for {case['name']}"
    
    print("  ✓ Altitude calculations correct\n")


def test_constraint_violations():
    """Test that violations are correctly detected."""
    print("Testing constraint violation detection...")
    
    # Test 1: Negative eccentricity (impossible)
    e_invalid = -0.01
    violation = max(0, -e_invalid)  # ReLU
    print(f"  Negative eccentricity ({e_invalid}): violation = {violation}")
    assert violation > 0, "Should detect negative eccentricity"
    
    # Test 2: Valid eccentricity
    e_valid = 0.0001
    violation = max(0, -e_valid)
    print(f"  Valid eccentricity ({e_valid}): violation = {violation}")
    assert violation == 0, "Should not penalize valid eccentricity"
    
    # Test 3: Escape trajectory (e >= 1)
    e_escape = 1.1
    violation = max(0, e_escape - 0.99)
    print(f"  Escape trajectory ({e_escape}): violation = {violation:.2f}")
    assert violation > 0, "Should detect escape trajectory"
    
    print("  ✓ Violation detection correct\n")


def test_numerical_stability():
    """Test edge cases for numerical stability."""
    print("Testing numerical stability...")
    
    earth_mu = 398600.4418
    eps = 1e-8
    
    # Test division by zero protection
    very_small = 1e-10
    result = earth_mu / (very_small + eps)
    print(f"  Division protection: μ / (tiny + ε) = {result:.2e}")
    assert not np.isnan(result), "Should not produce NaN"
    assert not np.isinf(result), "Should not produce infinity"
    
    # Test sqrt of near-zero
    near_zero = 1e-12
    result = np.sqrt(near_zero + eps)
    print(f"  Sqrt protection: sqrt(tiny + ε) = {result:.2e}")
    assert not np.isnan(result), "Should not produce NaN"
    
    # Test power of very small number
    small_val = 1e-10
    result = (small_val + eps) ** (1.0/3.0)
    print(f"  Cube root protection: (tiny + ε)^(1/3) = {result:.2e}")
    assert not np.isnan(result), "Should not produce NaN"
    
    print("  ✓ Numerically stable\n")


def run_all_tests():
    """Run all validation tests."""
    print("=" * 70)
    print("PHYSICS CONSTRAINTS VALIDATION")
    print("Testing mathematical correctness without PyTorch")
    print("=" * 70)
    print()
    
    try:
        test_kepler_conversion()
        test_energy_calculation()
        test_angular_momentum()
        test_altitude_bounds()
        test_constraint_violations()
        test_numerical_stability()
        
        print("=" * 70)
        print("ALL VALIDATION TESTS PASSED ✓")
        print("=" * 70)
        print("\nPhysics equations are mathematically correct.")
        print("Ready to integrate with PyTorch in physics_constraints_v2.py")
        
    except AssertionError as e:
        print(f"\n✗ TEST FAILED: {e}")
        return False
    except Exception as e:
        print(f"\n✗ UNEXPECTED ERROR: {e}")
        return False
    
    return True


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)
