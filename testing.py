import subprocess
for i in range(10):
    print("Running test", i)
    subprocess.run(["python3", "q2.py", "--seed", str(100 + i), "--scale", "True"])
    subprocess.run(["python3", "q2.py", "--seed", str(100 + i), "--scale", "False"])