"""
Test script to debug API connection and data format.
Location: test_api.py
"""

import requests
import json
from datetime import datetime, timedelta

API_BASE_URL = "http://192.168.20.136:8001"
API_ENDPOINT = "/fused_embeddings"
API_URL = API_BASE_URL + API_ENDPOINT

def test_api_connection():
    """Test basic API connection."""
    print("=== Testing API Connection ===\n")
    
    try:
        response = requests.get(f"{API_BASE_URL}/", timeout=10)
        print(f"Base URL reachable: {response.status_code}")
    except Exception as e:
        print(f"Cannot reach base URL: {e}")
        return False
    
    return True


def test_api_with_different_formats():
    """Test API with different date formats and ranges."""
    
    test_cases = [
        # Test 1: Original format
        {
            "name": "ISO format with T",
            "start": "2025-10-20T05:33:00",
            "end": "2025-10-20T09:30:00"
        },
        # Test 2: With timezone
        {
            "name": "ISO format with timezone",
            "start": "2025-10-20T05:33:00+00:00",
            "end": "2025-10-20T09:30:00+00:00"
        },
        # Test 3: Different date format
        {
            "name": "Different date format",
            "start": "2025-10-20 05:33:00",
            "end": "2025-10-20 09:30:00"
        },
        # Test 4: Longer date range
        {
            "name": "Full day",
            "start": "2025-10-20T00:00:00",
            "end": "2025-10-21T00:00:00"
        },
        # Test 5: Even longer range
        {
            "name": "Full week",
            "start": "2025-10-13T00:00:00",
            "end": "2025-10-21T00:00:00"
        },
        # Test 6: Previous dates
        {
            "name": "Previous dates",
            "start": "2025-10-01T00:00:00",
            "end": "2025-10-10T00:00:00"
        }
    ]
    
    print("=== Testing Different Date Formats ===\n")
    
    for test in test_cases:
        print(f"Test: {test['name']}")
        print(f"  Start: {test['start']}")
        print(f"  End:   {test['end']}")
        
        params = {
            "start_date": test['start'],
            "end_date": test['end']
        }
        
        try:
            response = requests.get(API_URL, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            record_count = len(data.get('data', []))
            print(f"  Status: ✓ {response.status_code}")
            print(f"  Records: {record_count}")
            
            if record_count > 0:
                print(f"  Sample record keys: {list(data['data'][0].keys())}")
                sample = data['data'][0]
                print(f"  Sample: {json.dumps(sample, indent=2, default=str)[:300]}...")
            
        except Exception as e:
            print(f"  Status: ✗ Error: {e}")
        
        print()


def test_api_without_params():
    """Test API without any parameters."""
    print("=== Testing API Without Parameters ===\n")
    
    try:
        response = requests.get(API_URL, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        print(f"Status: {response.status_code}")
        print(f"Response keys: {list(data.keys())}")
        print(f"Full response: {json.dumps(data, indent=2, default=str)[:500]}...")
        
    except Exception as e:
        print(f"Error: {e}")
    
    print()


def check_api_documentation():
    """Try to find API documentation endpoints."""
    print("=== Checking for API Documentation ===\n")
    
    endpoints = [
        "/docs",
        "/swagger",
        "/help",
        "/info",
        "/status",
        "/health"
    ]
    
    for endpoint in endpoints:
        try:
            url = API_BASE_URL + endpoint
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                print(f"✓ Found: {url}")
                print(f"  Content length: {len(response.text)}")
        except:
            pass
    
    print()


def main():
    """Run all tests."""
    print("╔════════════════════════════════════════╗")
    print("║     NetWeaver API Debug Script             ║")
    print("╚════════════════════════════════════════╝\n")
    
    # Test 1: Basic connection
    if not test_api_connection():
        print("ERROR: Cannot reach API server. Check the IP and port.")
        print(f"Trying to reach: {API_BASE_URL}")
        return
    
    # Test 2: Check documentation
    check_api_documentation()
    
    # Test 3: Try without parameters
    test_api_without_params()
    
    # Test 4: Different date formats
    test_api_with_different_formats()
    
    print("\n" + "="*50)
    print("DEBUGGING SUMMARY:")
    print("="*50)
    print("""
Possible issues to check:
1. API server is running and accessible
2. Date format matches API expectations
3. API expects different parameter names
4. Date range has no data
5. API requires authentication headers

Next steps:
- Check API server logs for error messages
- Verify database contains data for the date range
- Test API directly in browser or Postman:
  http://192.168.20.136:8001/fused_embeddings?start_date=2025-10-20&end_date=2025-10-21
""")


if __name__ == "__main__":
    main()