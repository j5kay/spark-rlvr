# spark-rlvr #
A loose collection of RLVR-based tools with a slant on the (clustered) DGX Spark hardware platform

Its a WIP folks...


## DGX Spark ##
### First-time setup ###
- Read through `vllm-dgx-spark/README.md` for requirements
- Create the **vllm_cluster** environment:
    ```
    conda env create -f vllm-dgx-spark/environment.yml
    ```

### Launch cluster ###
```
conda activate vllm_cluster
cd vllm-dgx-spark
./start_cluster.sh
```
**Notes**:
  - Edit `config.local.env` for desired settings
  - Equivalent environment vars can be used for runtime overrides

Once launched, `vLLM` with the specified __$MODEL__ will be available for use at `http://localhost:8000` (also on `http://{ip_address_of_main_Ray_node}:8000`).

### Verification ###
- Served model details
  ```
  curl http://localhost:8000/v1/models
  ```
- Sample prompt response
  ```
  curl http://localhost:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"openai/gpt-oss-20b","messages":[{"role":"user","content":"Hello"}]}'
  ```
