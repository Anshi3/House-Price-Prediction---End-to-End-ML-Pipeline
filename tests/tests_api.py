"""
Complete API Testing Script
============================
API ko thoroughly test karne ke liye!

Run kaise kare:
1. Terminal 1: API start karo
   cd api
   uvicorn main:app --reload

2. Terminal 2: Test script run karo
   python test_api.py
"""

import requests
import json
import time
from typing import Dict, List
from colorama import init, Fore, Style
import sys

# Colorama initialize (colored output ke liye)
init(autoreset=True)

# ============================================
# CONFIGURATION
# ============================================
BASE_URL = "http://localhost:8000"
HEADERS = {"Content-Type": "application/json"}

# ============================================
# TEST DATA SAMPLES
# ============================================

# Sample 1: Average House (Middle-income area)
SAMPLE_HOUSE_1 = {
    "MedInc": 3.5,
    "HouseAge": 15.0,
    "AveRooms": 5.0,
    "AveBedrms": 2.0,
    "Population": 1200.0,
    "AveOccup": 3.0,
    "Latitude": 37.5,
    "Longitude": -122.0
}

# Sample 2: Expensive House (High-income area)
SAMPLE_HOUSE_2 = {
    "MedInc": 8.0,
    "HouseAge": 10.0,
    "AveRooms": 7.0,
    "AveBedrms": 3.0,
    "Population": 800.0,
    "AveOccup": 2.5,
    "Latitude": 37.8,
    "Longitude": -122.4
}

# Sample 3: Budget House (Low-income area)
SAMPLE_HOUSE_3 = {
    "MedInc": 1.5,
    "HouseAge": 35.0,
    "AveRooms": 4.0,
    "AveBedrms": 1.5,
    "Population": 2000.0,
    "AveOccup": 4.0,
    "Latitude": 36.5,
    "Longitude": -121.0
}

# Sample 4: Luxury House (Very high-income)
SAMPLE_HOUSE_4 = {
    "MedInc": 12.0,
    "HouseAge": 5.0,
    "AveRooms": 8.5,
    "AveBedrms": 4.0,
    "Population": 500.0,
    "AveOccup": 2.0,
    "Latitude": 38.0,
    "Longitude": -122.5
}

# Invalid sample (testing validation)
INVALID_HOUSE = {
    "MedInc": -1.0,  # Negative (should fail)
    "HouseAge": 15.0,
    "AveRooms": 5.0,
    "AveBedrms": 2.0,
    "Population": 1200.0,
    "AveOccup": 3.0,
    "Latitude": 37.5,
    "Longitude": -122.0
}

# ============================================
# HELPER FUNCTIONS
# ============================================

def print_header(text: str):
    """Print colored header"""
    print("\n" + "="*60)
    print(Fore.CYAN + Style.BRIGHT + text.center(60))
    print("="*60)

def print_success(text: str):
    """Print success message"""
    print(Fore.GREEN + "✅ " + text)

def print_error(text: str):
    """Print error message"""
    print(Fore.RED + "❌ " + text)

def print_info(text: str):
    """Print info message"""
    print(Fore.YELLOW + "ℹ️  " + text)

def print_result(label: str, value):
    """Print test result"""
    print(Fore.WHITE + f"   {label}: " + Fore.MAGENTA + str(value))

# ============================================
# TEST FUNCTIONS
# ============================================

def test_server_running():
    """Test 1: Check if server is running"""
    print_header("TEST 1: Server Running Check")
    
    try:
        response = requests.get(f"{BASE_URL}/", timeout=5)
        
        if response.status_code == 200:
            print_success("Server is running!")
            print_result("Status Code", response.status_code)
            print_result("Response", response.json())
            return True
        else:
            print_error(f"Server responded with status {response.status_code}")
            return False
            
    except requests.exceptions.ConnectionError:
        print_error("Cannot connect to server!")
        print_info("Make sure API is running: uvicorn main:app --reload")
        return False
    except Exception as e:
        print_error(f"Error: {str(e)}")
        return False

def test_health_endpoint():
    """Test 2: Health check endpoint"""
    print_header("TEST 2: Health Check Endpoint")
    
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=5)
        
        if response.status_code == 200:
            data = response.json()
            print_success("Health check passed!")
            print_result("Status", data.get('status'))
            print_result("Model Loaded", data.get('model_loaded'))
            print_result("Model Name", data.get('model_name'))
            print_result("Model Accuracy", f"{data.get('model_accuracy'):.4f}")
            return True
        else:
            print_error(f"Health check failed: {response.status_code}")
            return False
            
    except Exception as e:
        print_error(f"Error: {str(e)}")
        return False

def test_single_prediction(house_data: Dict, label: str):
    """Test 3: Single house prediction"""
    print_header(f"TEST 3: Single Prediction - {label}")
    
    try:
        start_time = time.time()
        response = requests.post(
            f"{BASE_URL}/predict",
            headers=HEADERS,
            json=house_data,
            timeout=10
        )
        elapsed_time = time.time() - start_time
        
        if response.status_code == 200:
            data = response.json()
            print_success(f"Prediction successful for {label}")
            print_result("Predicted Price", data.get('predicted_price_formatted'))
            print_result("Raw Price", f"${data.get('predicted_price'):,.2f}")
            print_result("Confidence (R²)", f"{data.get('confidence_score'):.4f}")
            print_result("Model Version", data.get('model_version'))
            print_result("Response Time", f"{elapsed_time:.3f}s")
            return True
        else:
            print_error(f"Prediction failed: {response.status_code}")
            print_result("Error", response.json())
            return False
            
    except Exception as e:
        print_error(f"Error: {str(e)}")
        return False

def test_invalid_input():
    """Test 4: Invalid input validation"""
    print_header("TEST 4: Input Validation (Negative Value)")
    
    try:
        response = requests.post(
            f"{BASE_URL}/predict",
            headers=HEADERS,
            json=INVALID_HOUSE,
            timeout=10
        )
        
        if response.status_code == 422:  # Validation error expected
            print_success("Validation working correctly!")
            print_info("API rejected invalid input (as expected)")
            print_result("Status Code", response.status_code)
            return True
        elif response.status_code == 200:
            print_error("API accepted invalid input (should reject!)")
            return False
        else:
            print_info(f"Unexpected status: {response.status_code}")
            return False
            
    except Exception as e:
        print_error(f"Error: {str(e)}")
        return False

def test_batch_prediction():
    """Test 5: Batch prediction"""
    print_header("TEST 5: Batch Prediction (3 Houses)")
    
    batch_data = {
        "houses": [SAMPLE_HOUSE_1, SAMPLE_HOUSE_2, SAMPLE_HOUSE_3]
    }
    
    try:
        start_time = time.time()
        response = requests.post(
            f"{BASE_URL}/predict/batch",
            headers=HEADERS,
            json=batch_data,
            timeout=15
        )
        elapsed_time = time.time() - start_time
        
        if response.status_code == 200:
            data = response.json()
            print_success("Batch prediction successful!")
            print_result("Total Predictions", data.get('total_predictions'))
            print_result("Response Time", f"{elapsed_time:.3f}s")
            
            print("\n   📊 Individual Predictions:")
            for i, pred in enumerate(data.get('predictions', []), 1):
                print(f"   House {i}: {pred['predicted_price_formatted']}")
            
            return True
        else:
            print_error(f"Batch prediction failed: {response.status_code}")
            return False
            
    except Exception as e:
        print_error(f"Error: {str(e)}")
        return False

def test_model_info():
    """Test 6: Model info endpoint"""
    print_header("TEST 6: Model Information Endpoint")
    
    try:
        response = requests.get(f"{BASE_URL}/model/info", timeout=5)
        
        if response.status_code == 200:
            data = response.json()
            print_success("Model info retrieved!")
            print_result("Model Type", data.get('model_details', {}).get('model_type'))
            print_result("Test R²", data.get('model_performance', {}).get('r2_score'))
            print_result("Total Features", data.get('total_features'))
            return True
        else:
            print_error(f"Failed to get model info: {response.status_code}")
            return False
            
    except Exception as e:
        print_error(f"Error: {str(e)}")
        return False

def test_feature_info():
    """Test 7: Feature info endpoint"""
    print_header("TEST 7: Feature Information Endpoint")
    
    try:
        response = requests.get(f"{BASE_URL}/features/info", timeout=5)
        
        if response.status_code == 200:
            data = response.json()
            print_success("Feature info retrieved!")
            print_result("Required Features", len(data.get('required_features', [])))
            print("\n   📝 Feature Descriptions:")
            for feature, desc in list(data.get('feature_descriptions', {}).items())[:3]:
                print(f"   • {feature}: {desc}")
            return True
        else:
            print_error(f"Failed to get feature info: {response.status_code}")
            return False
            
    except Exception as e:
        print_error(f"Error: {str(e)}")
        return False

def test_performance_benchmark():
    """Test 8: API Performance Benchmark"""
    print_header("TEST 8: Performance Benchmark (10 Requests)")
    
    try:
        times = []
        
        for i in range(10):
            start = time.time()
            response = requests.post(
                f"{BASE_URL}/predict",
                headers=HEADERS,
                json=SAMPLE_HOUSE_1,
                timeout=10
            )
            elapsed = time.time() - start
            
            if response.status_code == 200:
                times.append(elapsed)
            else:
                print_error(f"Request {i+1} failed")
                return False
        
        avg_time = sum(times) / len(times)
        min_time = min(times)
        max_time = max(times)
        
        print_success("Performance benchmark complete!")
        print_result("Average Response Time", f"{avg_time:.3f}s")
        print_result("Fastest Response", f"{min_time:.3f}s")
        print_result("Slowest Response", f"{max_time:.3f}s")
        
        if avg_time < 0.5:
            print_success("Excellent performance! (< 500ms)")
        elif avg_time < 1.0:
            print_info("Good performance (< 1s)")
        else:
            print_error("Slow performance (> 1s)")
        
        return True
        
    except Exception as e:
        print_error(f"Error: {str(e)}")
        return False

def test_edge_cases():
    """Test 9: Edge cases"""
    print_header("TEST 9: Edge Cases Testing")
    
    edge_cases = [
        ("Minimum values", {
            "MedInc": 0.5,
            "HouseAge": 1.0,
            "AveRooms": 1.0,
            "AveBedrms": 0.5,
            "Population": 3.0,
            "AveOccup": 1.0,
            "Latitude": 32.0,
            "Longitude": -125.0
        }),
        ("Maximum values", {
            "MedInc": 15.0,
            "HouseAge": 52.0,
            "AveRooms": 20.0,
            "AveBedrms": 10.0,
            "Population": 10000.0,
            "AveOccup": 20.0,
            "Latitude": 42.0,
            "Longitude": -114.0
        })
    ]
    
    all_passed = True
    
    for label, data in edge_cases:
        try:
            response = requests.post(
                f"{BASE_URL}/predict",
                headers=HEADERS,
                json=data,
                timeout=10
            )
            
            if response.status_code == 200:
                result = response.json()
                print_success(f"{label}: {result['predicted_price_formatted']}")
            else:
                print_error(f"{label}: Failed")
                all_passed = False
                
        except Exception as e:
            print_error(f"{label}: Error - {str(e)}")
            all_passed = False
    
    return all_passed

# ============================================
# RUN ALL TESTS
# ============================================

def run_all_tests():
    """Run complete test suite"""
    
    print("\n" + "="*60)
    print(Fore.CYAN + Style.BRIGHT + "🧪 ML API TESTING SUITE".center(60))
    print("="*60)
    
    tests = [
        ("Server Running", test_server_running),
        ("Health Check", test_health_endpoint),
        ("Single Prediction (Average)", lambda: test_single_prediction(SAMPLE_HOUSE_1, "Average House")),
        ("Single Prediction (Expensive)", lambda: test_single_prediction(SAMPLE_HOUSE_2, "Expensive House")),
        ("Single Prediction (Budget)", lambda: test_single_prediction(SAMPLE_HOUSE_3, "Budget House")),
        ("Single Prediction (Luxury)", lambda: test_single_prediction(SAMPLE_HOUSE_4, "Luxury House")),
        ("Input Validation", test_invalid_input),
        ("Batch Prediction", test_batch_prediction),
        ("Model Info", test_model_info),
        ("Feature Info", test_feature_info),
        ("Performance Benchmark", test_performance_benchmark),
        ("Edge Cases", test_edge_cases)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
            time.sleep(0.5)  # Small delay between tests
        except Exception as e:
            print_error(f"Test '{test_name}' crashed: {str(e)}")
            results.append((test_name, False))
    
    # Print summary
    print_header("TEST SUMMARY")
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = Fore.GREEN + "✅ PASS" if result else Fore.RED + "❌ FAIL"
        print(f"{test_name:.<40} {status}")
    
    print("\n" + "="*60)
    percentage = (passed / total) * 100
    
    if percentage == 100:
        print(Fore.GREEN + Style.BRIGHT + f"🎉 ALL TESTS PASSED! ({passed}/{total})".center(60))
    elif percentage >= 80:
        print(Fore.YELLOW + Style.BRIGHT + f"⚠️  MOSTLY PASSED ({passed}/{total}) - {percentage:.1f}%".center(60))
    else:
        print(Fore.RED + Style.BRIGHT + f"❌ MANY FAILURES ({passed}/{total}) - {percentage:.1f}%".center(60))
    
    print("="*60 + "\n")
    
    return passed == total

# ============================================
# INTERACTIVE MODE
# ============================================

def interactive_mode():
    """Interactive testing mode"""
    print_header("INTERACTIVE MODE")
    print("\nEnter house details for prediction:")
    
    try:
        house_data = {
            "MedInc": float(input("Median Income (0.5-15.0): ")),
            "HouseAge": float(input("House Age (1-52): ")),
            "AveRooms": float(input("Average Rooms (1-20): ")),
            "AveBedrms": float(input("Average Bedrooms (0.5-10): ")),
            "Population": float(input("Population (3-10000): ")),
            "AveOccup": float(input("Average Occupancy (1-20): ")),
            "Latitude": float(input("Latitude (32-42): ")),
            "Longitude": float(input("Longitude (-125 to -114): "))
        }
        
        response = requests.post(
            f"{BASE_URL}/predict",
            headers=HEADERS,
            json=house_data,
            timeout=10
        )
        
        if response.status_code == 200:
            data = response.json()
            print_success(f"\nPredicted Price: {data['predicted_price_formatted']}")
            print_result("Confidence", f"{data['confidence_score']:.4f}")
        else:
            print_error("Prediction failed!")
            print(response.json())
            
    except KeyboardInterrupt:
        print("\n\nExiting...")
    except Exception as e:
        print_error(f"Error: {str(e)}")

# ============================================
# MAIN
# ============================================

if __name__ == "__main__":
    print(Fore.CYAN + Style.BRIGHT + """
    ╔════════════════════════════════════════════════════════╗
    ║       ML API Testing Suite - House Price Prediction    ║
    ║                        v1.0.0                          ║
    ╚════════════════════════════════════════════════════════╝
    """)
    
    if len(sys.argv) > 1 and sys.argv[1] == "--interactive":
        interactive_mode()
    else:
        success = run_all_tests()
        
        if success:
            print(Fore.GREEN + "✅ API is production ready!")
        else:
            print(Fore.RED + "❌ Some tests failed. Check logs above.")
        
        print("\nTip: Run with --interactive flag for manual testing")
        print("Command: python test_api.py --interactive")