#!/usr/bin/env python3
"""
FINAL TEST - Comprehensive check before modifying main code
"""

import requests
import os
import time


def test_all_scenarios():
    print("=== FINAL COMPREHENSIVE TEST ===")
    print("Testing all possible scenarios to pinpoint the issue")
    print()

    # Test 1: Debug endpoint (should work)
    print("1. Testing debug endpoint...")
    try:
        response = requests.get("http://localhost:5000/debug/audio_emotion", timeout=10)
        data = response.json()
        debug_ok = data['lengths']['metrics'] == 19
        print(f"   ✅ Debug endpoint: {debug_ok} (length: {data['lengths']['metrics']})")
    except Exception as e:
        print(f"   ❌ Debug endpoint failed: {e}")
        debug_ok = False

    # Test 2: Real processing endpoint (new one we added)
    print("2. Testing real processing simulation...")
    try:
        response = requests.get("http://localhost:5000/debug/real_processing", timeout=10)
        data = response.json()
        real_ok = data['audio_emotion_label_length'] == 19
        print(f"   ✅ Real processing: {real_ok} (length: {data['audio_emotion_label_length']})")
        print(f"   Value: '{data['audio_emotion_label_value']}'")
    except Exception as e:
        print(f"   ❌ Real processing failed: {e}")
        real_ok = False

    # Test 3: Actual file upload with proper extension
    print("3. Testing actual file upload...")
    upload_ok = False
    try:
        # Create a proper test file
        test_file_path = "test_final.mp4"
        with open(test_file_path, "wb") as f:
            # Create a minimal valid MP4 header
            f.write(b'\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom\x00\x00\x00\x08free')

        with open(test_file_path, "rb") as f:
            response = requests.post(
                "http://localhost:5000/analyze",
                files={"file": f},
                data={"async": "true"},
                timeout=30
            )

        if response.status_code == 202:
            job_id = response.json().get("job_id")
            print(f"   ✅ Upload successful. Job ID: {job_id}")

            # Wait for processing
            time.sleep(5)

            # Check job result
            job_response = requests.get(f"http://localhost:5000/job/{job_id}")
            if job_response.status_code == 200:
                job_data = job_response.json()
                status = job_data.get('status')
                print(f"   Job status: {status}")

                if status == 'done' and job_data.get('result'):
                    result = job_data['result']
                    metrics_label = result.get('metrics', {}).get('audio_emotion_label', 'MISSING')
                    audio_label = result.get('audio_emotion', {}).get('pred_label', 'MISSING')

                    print(f"   Metrics audio_emotion_label: '{metrics_label}' (length: {len(metrics_label)})")
                    print(f"   Audio emotion pred_label: '{audio_label}' (length: {len(audio_label)})")

                    upload_ok = metrics_label == 'windows_unsupported' and len(metrics_label) == 19

                    if metrics_label != audio_label:
                        print("   ❌ MISMATCH: Metrics vs Audio emotion values differ!")
                    elif len(metrics_label) != 19:
                        print("   ❌ TRUNCATION: Length is not 19 characters!")
                    else:
                        print("   ✅ Perfect match and correct length!")

        else:
            print(f"   ❌ Upload failed: {response.status_code} - {response.text}")

    except Exception as e:
        print(f"   ❌ Upload test failed: {e}")

    finally:
        # Clean up
        if os.path.exists("test_final.mp4"):
            os.remove("test_final.mp4")

    # Test 4: Direct database check (if possible)
    print("4. Testing direct database access...")
    try:
        # Try to access the jobs endpoint to see raw data
        jobs_response = requests.get("http://localhost:5000/jobs")
        if jobs_response.status_code == 200:
            print("   ✅ Jobs endpoint accessible")
        else:
            print("   ℹ️ Jobs endpoint not available (normal)")
    except Exception as e:
        print(f"   ℹ️ Jobs endpoint test: {e}")

    # Summary
    print("\n" + "=" * 50)
    print("FINAL TEST SUMMARY:")
    print(f"Debug endpoint: {'✅ PASS' if debug_ok else '❌ FAIL'}")
    print(f"Real processing: {'✅ PASS' if real_ok else '❌ FAIL'}")
    print(f"File upload: {'✅ PASS' if upload_ok else '❌ FAIL'}")

    if debug_ok and real_ok and not upload_ok:
        print("\n🎯 CONCLUSION: The issue is in the ACTUAL FILE PROCESSING pipeline!")
        print("   The truncation happens during real file analysis, not in basic logic.")
    elif not debug_ok:
        print("\n🎯 CONCLUSION: Basic debug test fails - fundamental issue!")
    else:
        print("\n🎯 CONCLUSION: All tests pass - issue might be intermittent!")

    print("=" * 50)


if __name__ == "__main__":
    test_all_scenarios()