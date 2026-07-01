import random

class NetworkSimulator:
    def simulate_sync_exchange(self, env, device):
        # 1. Realistic Network Jitter (Log-Normal or Base + Absolute Noise)
        # This creates a realistic "long tail" of network lag
        base_latency = 0.010
        forward_delay = base_latency + abs(random.gauss(0, 0.005))
        backward_delay = base_latency + abs(random.gauss(0, 0.010)) # Downloads usually take slightly longer
        
        # 2. NTP Timestamp Generation
        t1 = device.local_time
        t2 = env.sim_time + forward_delay
        t3 = t2 + 0.002 # Tiny server processing time
        
        # Advance both clocks while the packet travels back
        env.advance_time(forward_delay + 0.002 + backward_delay)
        device.local_time += (forward_delay + 0.002 + backward_delay) 
        
        t4 = device.local_time

        # 3. Standard NTP Math
        calculated_offset = ((t2 - t1) + (t3 - t4)) / 2
        rtt = (t4 - t1) - (t3 - t2) 
        
        # 4. Actually correct the device's clock!
        # The offset is (Server - Client), so we add it to the client to sync
        device.local_time += calculated_offset
        
        return round(rtt, 4), round(calculated_offset, 6)