from echo_env import EchoAction, EchoEnv

# Automatically start container and connect
client = EchoEnv(base_url="https://openenv-echo-env.hf.space")
# client = EchoEnv.from_env("openenv/echo-env")

# Reset the environment
result = client.reset()
print(result.observation.echoed_message)  # "Echo environment ready!"

# Send messages
result = client.step(EchoAction(message="Hello, World!"))
print(result.observation.echoed_message)  # "Hello, World!"
print(result.reward)  # 1.3 (based on message length)

# Cleanup
client.close()  # Stops and removes container