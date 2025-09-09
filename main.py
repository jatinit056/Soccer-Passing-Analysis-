#!/usr/bin/env python3
"""
Soccer Passing Analysis Tool
Uses NetworkX for graph analysis, Pandas for data manipulation, 
NumPy for numerical operations, and Tabulate for display.
"""

import numpy as np
import pandas as pd
import networkx as nx
from tabulate import tabulate
import random
from collections import defaultdict


class SoccerPassingAnalyzer:

    def __init__(self):
        self.G = nx.DiGraph()  # Directed graph for passing network
        self.pass_data = []
        self.player_stats = defaultdict(lambda: {
            'passes_made': 0,
            'passes_received': 0,
            'successful_passes': 0
        })

    def generate_sample_data(self, num_players=11, num_passes=50):
        """Generate sample passing data for demonstration"""
        players = [f"Player_{i+1}" for i in range(num_players)]

        # Add players as nodes
        for player in players:
            self.G.add_node(player)

        # Generate random passes
        for _ in range(num_passes):
            passer = random.choice(players)
            receiver = random.choice([p for p in players if p != passer])
            success = random.choice([True, True, True,
                                     False])  # 75% success rate

            pass_data = {
                'passer': passer,
                'receiver': receiver,
                'success': success,
                'distance': round(random.uniform(5, 50), 1),
                'time': random.randint(1, 90)
            }

            self.pass_data.append(pass_data)

            # Update graph and stats
            if success:
                if self.G.has_edge(passer, receiver):
                    self.G[passer][receiver]['weight'] += 1
                else:
                    self.G.add_edge(passer, receiver, weight=1)

                self.player_stats[passer]['successful_passes'] += 1

            self.player_stats[passer]['passes_made'] += 1
            self.player_stats[receiver]['passes_received'] += 1

    def analyze_passing_network(self):
        """Analyze the passing network using NetworkX"""
        print("=== PASSING NETWORK ANALYSIS ===\n")

        # Basic network statistics
        print(f"Total Players: {self.G.number_of_nodes()}")
        print(f"Total Passing Connections: {self.G.number_of_edges()}")
        print(f"Network Density: {nx.density(self.G):.3f}\n")

        # Most connected players (by degree centrality)
        centrality = nx.degree_centrality(self.G)
        sorted_centrality = sorted(centrality.items(),
                                   key=lambda x: x[1],
                                   reverse=True)

        print("Top Players by Connection Centrality:")
        centrality_table = []
        for player, score in sorted_centrality[:5]:
            centrality_table.append([player, f"{score:.3f}"])

        print(
            tabulate(centrality_table,
                     headers=["Player", "Centrality Score"],
                     tablefmt="grid"))
        print()

        # Betweenness centrality (players who act as bridges)
        if len(self.G.edges()) > 0:
            betweenness = nx.betweenness_centrality(self.G)
            sorted_betweenness = sorted(betweenness.items(),
                                        key=lambda x: x[1],
                                        reverse=True)

            print("Top Players by Betweenness Centrality (Key Connectors):")
            betweenness_table = []
            for player, score in sorted_betweenness[:5]:
                betweenness_table.append([player, f"{score:.3f}"])

            print(
                tabulate(betweenness_table,
                         headers=["Player", "Betweenness Score"],
                         tablefmt="grid"))
            print()

    def analyze_player_statistics(self):
        """Analyze individual player statistics using Pandas and NumPy"""
        print("=== PLAYER STATISTICS ANALYSIS ===\n")

        # Convert to DataFrame for easier analysis
        stats_data = []
        for player, stats in self.player_stats.items():
            pass_accuracy = (stats['successful_passes'] /
                             stats['passes_made'] *
                             100) if stats['passes_made'] > 0 else 0
            stats_data.append({
                'Player': player,
                'Passes Made': stats['passes_made'],
                'Passes Received': stats['passes_received'],
                'Successful Passes': stats['successful_passes'],
                'Pass Accuracy (%)': round(pass_accuracy, 1)
            })

        df = pd.DataFrame(stats_data)
        df = df.sort_values('Passes Made', ascending=False)

        print("Player Statistics Summary:")
        print(
            tabulate(df.values.tolist(),
                     headers=df.columns.tolist(),
                     tablefmt="grid"))
        print()

        # Statistical analysis using NumPy
        passes_made = df['Passes Made'].values
        pass_accuracy = df['Pass Accuracy (%)'].values

        print("Statistical Summary:")
        summary_stats = [
            ["Average Passes Made", f"{np.mean(passes_made):.1f}"],
            ["Std Dev Passes Made", f"{np.std(passes_made):.1f}"],
            ["Average Pass Accuracy", f"{np.mean(pass_accuracy):.1f}%"],
            ["Std Dev Pass Accuracy", f"{np.std(pass_accuracy):.1f}%"],
            ["Most Active Player", df.iloc[0]['Player']],
            [
                "Most Accurate Player",
                df.loc[df['Pass Accuracy (%)'].idxmax()]['Player']
            ]
        ]

        print(
            tabulate(summary_stats,
                     headers=["Metric", "Value"],
                     tablefmt="grid"))
        print()

    def analyze_pass_patterns(self):
        """Analyze passing patterns and distances"""
        print("=== PASS PATTERN ANALYSIS ===\n")

        df = pd.DataFrame(self.pass_data)

        # Success rate analysis
        overall_success = df['success'].mean() * 100
        print(f"Overall Pass Success Rate: {overall_success:.1f}%\n")

        # Distance analysis
        successful_passes = df[df['success'] == True]
        failed_passes = df[df['success'] == False]

        distance_analysis = [
            [
                "Successful Passes",
                len(successful_passes),
                f"{successful_passes['distance'].mean():.1f}m"
            ],
            [
                "Failed Passes",
                len(failed_passes), f"{failed_passes['distance'].mean():.1f}m"
            ],
            [
                "Short Passes (<15m)",
                len(df[df['distance'] < 15]),
                f"{(df[df['distance'] < 15]['success'].mean() * 100):.1f}%"
            ],
            [
                "Medium Passes (15-30m)",
                len(df[(df['distance'] >= 15) & (df['distance'] < 30)]),
                f"{(df[(df['distance'] >= 15) & (df['distance'] < 30)]['success'].mean() * 100):.1f}%"
            ],
            [
                "Long Passes (>30m)",
                len(df[df['distance'] >= 30]),
                f"{(df[df['distance'] >= 30]['success'].mean() * 100):.1f}%"
            ]
        ]

        print("Pass Distance Analysis:")
        print(
            tabulate(
                distance_analysis,
                headers=["Pass Type", "Count", "Success Rate/Avg Distance"],
                tablefmt="grid"))
        print()

    def find_key_partnerships(self):
        """Find the most frequent passing partnerships"""
        print("=== KEY PASSING PARTNERSHIPS ===\n")

        partnerships = []
        for edge in self.G.edges(data=True):
            passer, receiver, data = edge
            partnerships.append([f"{passer} → {receiver}", data['weight']])

        partnerships.sort(key=lambda x: x[1], reverse=True)

        print("Most Frequent Passing Combinations:")
        print(
            tabulate(partnerships[:10],
                     headers=["Partnership", "Successful Passes"],
                     tablefmt="grid"))
        print()

    def run_analysis(self):
        """Run the complete analysis"""
        print("🏈 SOCCER PASSING ANALYSIS TOOL")
        print("=" * 50)
        print()

        # Generate sample data
        self.generate_sample_data(num_players=11, num_passes=75)

        # Run all analyses
        self.analyze_passing_network()
        self.analyze_player_statistics()
        self.analyze_pass_patterns()
        self.find_key_partnerships()

        print("Analysis Complete! 📊")


def main():
    """Main function to run the soccer passing analysis"""
    analyzer = SoccerPassingAnalyzer()
    analyzer.run_analysis()


if __name__ == "__main__":
    main()
