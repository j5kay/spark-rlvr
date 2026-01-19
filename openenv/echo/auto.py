from openenv import AutoEnv, AutoAction

# Load environment from installed package
env = AutoEnv.from_env("echo-env")

# Get the action class
EchoAction = AutoAction.from_env("echo-env")

# Use them together
result = env.reset()
result = env.step(EchoAction(message="Hello!"))
print(result.observation.echoed_message)  # "Hello!"

env.close()