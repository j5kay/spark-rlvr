from echo_env import EchoAction, EchoEnv

# Automatically start container and connect
client = EchoEnv(base_url="https://openenv-echo-env.hf.space")
# client = EchoEnv.from_hub("openenv/echo-env")

# Reset the environment
result = client.reset()
print(result.observation.echoed_message)  # "Echo environment ready!"

# Send messages
result = client.step(EchoAction(message="Hello, World! How are you doing?"))
print(result.observation.echoed_message)  # "Hello, World!"
print(result.reward)  # 3.2 (based on message length: len(message) / 10)

# Cleanup
client.close()  # Stops and removes container