To view ray dashbaord: 

- kubectl get pods -n cal-poly-mpanto01 | grep head
- kubectl port-forward <head-pod-name> 8265:8265 -n cal-poly-mpanto01
- http://localhost:8265