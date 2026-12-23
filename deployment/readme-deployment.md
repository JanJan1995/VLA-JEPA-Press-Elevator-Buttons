# Network setup example

Use the interface CIDR provided by your network administrator; never commit addresses or credentials.

```bash
sudo ip addr add "${ROBOT_INTERFACE_CIDR}" dev "${ROBOT_NETWORK_INTERFACE}"
ping robot-controller
ssh H200
```
