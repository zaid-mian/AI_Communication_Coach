#!/usr/bin/env python3
"""
Quick test to verify the frontend receives correct data
"""

import requests


def test_frontend_data():
    print("=== FRONTEND VERIFICATION TEST ===")

    # Get a recent job result to see what frontend receives
    try:
        # Let's check if we can get any recent job
        response = requests.get("http://localhost:5000/job/e6e9defff8be446a92f2370c319a3952")

        if response.status_code == 200:
            job_data = response.json()
            print(f"Job status: {job_data.get('status')}")

            if job_data.get('result'):
                result = job_data['result']

                print(f"Metrics audio_emotion_label: '{result.get('metrics', {}).get('audio_emotion_label')}'")
                print(f"Audio emotion pred_label: '{result.get('audio_emotion', {}).get('pred_label')}'")

                # Check frontend display
                metrics_label = result.get('metrics', {}).get('audio_emotion_label', '')
                if metrics_label == 'windows_unsupported':
                    print("✅ Frontend will display: 'windows_unsupported'")
                else:
                    print(f"❌ Frontend will display: '{metrics_label}'")

        else:
            print("Could not access specific job, let's try a different approach")

    except Exception as e:
        print(f"Test failed: {e}")


if __name__ == "__main__":
    test_frontend_data()