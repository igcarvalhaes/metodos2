#!/usr/bin/env python3
"""
===============================================================================
TRABALHO 1 - MÉTODOS NUMÉRICOS PARA EQUAÇÕES DIFERENCIAIS II
UNIVERSIDADE DO ESTADO DO RIO DE JANEIRO - INSTITUTO POLITÉCNICO

Análise Comparativa de Soluções Analíticas para Equações de 
Advecção e Advecção-Difusão Unidimensionais

Autor: Igor Carvalhaes
Local: Nova Friburgo, 2025

===============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erf
import pandas as pd
import os
import warnings
from datetime import datetime

# Suprimir warnings desnecessários
warnings.filterwarnings('ignore')

# Configuração de estilo profissional para gráficos
try:
    plt.style.use('seaborn-v0_8')
except:
    plt.style.use('seaborn')

plt.rcParams.update({
    'figure.figsize': (12, 8),
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'legend.fontsize': 11,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'lines.linewidth': 2.5,
    'grid.alpha': 0.6,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

class AnaliseAdveccaoDifusao:
    """
    Classe principal para análise completa de equações de advecção e advecção-difusão.
    """
    
    def __init__(self, L=1.0, c0=1.0, x_min=-10.0, x_max=15.0, N=1000):
        """
        Inicializa os parâmetros do problema.
        """
        self.L = L
        self.c0 = c0
        self.x_min = x_min
        self.x_max = x_max
        self.N = N
        self.x = np.linspace(x_min, x_max, N)
        
        # Configurar diretórios
        self.setup_directories()
        
        # Registrar início da análise
        self.log_inicio()
    
    def setup_directories(self):
        """Cria diretório necessário."""
        if not os.path.exists('figuras'):
            os.makedirs('figuras')
            print("Diretório 'figuras' criado.")
    
    def log_inicio(self):
        """Registra o início da análise."""
        print("=" * 80)
        print("TRABALHO 1 - MÉTODOS NUMÉRICOS PARA EQUAÇÕES DIFERENCIAIS II")
        print("Análise de Equações de Advecção e Advecção-Difusão Unidimensionais")
        print("=" * 80)
        print(f"Iniciado em: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")
        print(f"Parâmetros: L = {self.L} m, c₀ = {self.c0}")
        print(f"Domínio: [{self.x_min}, {self.x_max}] m com {self.N} pontos")
        print("-" * 80)
    
    def solucao_adveccao_pura(self, x, t, u_bar):
        """
        Solução analítica da equação de advecção pura.
        
        Equacao: dc/dt + u*dc/dx = 0
        Solucao: Translacao pura do pulso inicial
        """
        centro = u_bar * t
        condicao = (x > -self.L + centro) & (x < self.L + centro)
        return np.where(condicao, self.c0, 0.0)
    
    def solucao_difusao_pura(self, x, t, D):
        """
        Solução analítica da equação de difusão pura.
        
        Equacao: dc/dt = D*d²c/dx²
        Solução: Espalhamento gaussiano
        """
        if t == 0:
            return np.where((x > -self.L) & (x < self.L), self.c0, 0.0)
        
        if D <= 0:
            return np.zeros_like(x)
        
        sqrt_4Dt = np.sqrt(4 * D * t)
        arg1 = (self.L + x) / sqrt_4Dt
        arg2 = (self.L - x) / sqrt_4Dt
        
        return (self.c0 / 2.0) * (erf(arg1) + erf(arg2))
    
    def solucao_adveccao_difusao(self, x, t, u_bar, D):
        """
        Solução analítica da equação de advecção-difusão.
        
        Equacao: dc/dt + u*dc/dx = D*d²c/dx²
        Solução: Combinação de translação e dispersão
        
        Referência: Equação (20) do trabalho original
        """
        if t == 0:
            return np.where((x > -self.L) & (x < self.L), self.c0, 0.0)
        
        if D <= 0:
            return self.solucao_adveccao_pura(x, t, u_bar)
        
        sqrt_4Dt = np.sqrt(4 * D * t)
        xi = x - u_bar * t  # Coordenada móvel
        
        arg1 = (self.L + xi) / sqrt_4Dt
        arg2 = (self.L - xi) / sqrt_4Dt
        
        return (self.c0 / 2.0) * (erf(arg1) + erf(arg2))
    

    
    def analisar_caso_individual(self, nome_caso, u_bar, D, tempos, descricao):
        """
        Analisa um caso individual e gera gráfico correspondente.
        """
        print(f"\nAnalisando Caso {nome_caso}: {descricao}")
        
        plt.figure(figsize=(12, 8))
        
        # Determinar tipo de problema e função apropriada
        if D <= 1e-6:
            tipo = "Advecção Pura"
            regime = "u = {:.1f} m/s".format(u_bar)
            func_solucao = self.solucao_adveccao_pura
            args_extras = (u_bar,)
        elif u_bar <= 1e-6:
            tipo = "Difusão Pura"
            regime = "D = {:.1e} m²/s".format(D)
            func_solucao = self.solucao_difusao_pura
            args_extras = (D,)
        else:
            if u_bar > 0.8:
                tipo = "Advecção Dominante"
            else:
                tipo = "Advecção-Difusão"
            regime = "u = {:.1f}, D = {:.1e}".format(u_bar, D)
            func_solucao = self.solucao_adveccao_difusao
            args_extras = (u_bar, D)
        
        # Cores e marcadores para cada tempo
        cores = ['#1f77b4', '#ff7f0e', '#2ca02c']
        marcadores = ['o', 's', '^']
        
        for i, t in enumerate(tempos):
            c = func_solucao(self.x, t, *args_extras)
            plt.plot(self.x, c, color=cores[i], linewidth=2.5,
                    label=f't = {t:.1f} s', marker=marcadores[i], 
                    markersize=3, markevery=50)
        
        # Configuração do gráfico
        plt.title(f'Caso {nome_caso}: {tipo}\n' + 
                 f'Parâmetros: {regime}', 
                 fontsize=14, pad=20)
        plt.xlabel('Posição x (m)', fontsize=12)
        plt.ylabel('Concentração c(x,t)', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend(loc='best')
        plt.ylim(-0.05, 1.15)
        plt.xlim(self.x_min, self.x_max)
        
        # Adicionar informações técnicas
        info_text = (f'Tipo: {tipo}\n'
                    f'Parâmetros: {regime}\n'
                    f'Condição inicial: c₀ = {self.c0}, L = {self.L} m')
        
        # Posicionar caixa de informações dependendo do caso
        if nome_caso in ['A', 'C']:
            x_pos, y_pos = 0.65, 0.25
        else:
            x_pos, y_pos = 0.02, 0.25
            
        plt.figtext(x_pos, y_pos, info_text, fontsize=10,
                   bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8))
        
        plt.tight_layout()
        
        # Salvar figura
        filename = f'figuras/caso_{nome_caso.lower()}_{tipo.lower().replace(" ", "_")}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Figura salva: {filename}")
        
        plt.show()
        
        # Retornar informações para análise posterior
        return {
            'nome': nome_caso,
            'tipo': tipo,
            'u_bar': u_bar,
            'D': D,
            'regime': regime
        }
    
    def analise_comparativa_final(self, casos_info, t_final=5.0):
        """
        Gera análise comparativa final de todos os casos.
        """
        print(f"\nGerando análise comparativa final para t = {t_final} s...")
        
        plt.figure(figsize=(14, 10))
        
        cores = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        estilos = ['-', '--', '-.', ':']
        marcadores = ['o', 's', '^', 'd']
        
        for i, info in enumerate(casos_info):
            nome_caso = info['nome']
            u_bar = info['u_bar']
            D = info['D']
            tipo = info['tipo']
            
            # Calcular solução apropriada
            if D <= 1e-6:
                c = self.solucao_adveccao_pura(self.x, t_final, u_bar)
                label = f'Caso {nome_caso}: {tipo}'
            elif u_bar <= 1e-6:
                c = self.solucao_difusao_pura(self.x, t_final, D)
                label = f'Caso {nome_caso}: {tipo}'
            else:
                c = self.solucao_adveccao_difusao(self.x, t_final, u_bar, D)
                if u_bar > 0.8:
                    regime_abrev = "Adv. Dom."
                else:
                    regime_abrev = "Adv.-Dif."
                label = f'Caso {nome_caso}: {regime_abrev}'
            
            plt.plot(self.x, c, color=cores[i], linestyle=estilos[i],
                    linewidth=3, label=label, marker=marcadores[i],
                    markersize=4, markevery=75)
        
        # Configuração do gráfico
        plt.title(f'Análise Comparativa dos Perfis de Concentração\n' + 
                 f'Tempo final: t = {t_final:.1f} s', fontsize=16, pad=20)
        plt.xlabel('Posição x (m)', fontsize=14)
        plt.ylabel('Concentração c(x,t)', fontsize=14)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend(loc='best', frameon=True, fancybox=True, shadow=True)
        plt.ylim(-0.05, 1.15)
        plt.xlim(self.x_min, self.x_max)
        
        # Adicionar anotações importantes
        plt.annotate('Advecção Pura\n(Translação)', xy=(5, 1), xytext=(7, 0.8),
                    arrowprops=dict(arrowstyle='->', color='blue', alpha=0.7),
                    fontsize=10, ha='center',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        
        plt.annotate('Difusão Pura\n(Espalhamento)', xy=(0, 0.4), xytext=(-5, 0.6),
                    arrowprops=dict(arrowstyle='->', color='orange', alpha=0.7),
                    fontsize=10, ha='center',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        
        # Informações do problema
        plt.figtext(0.02, 0.02,
                   f'Condições: c₀ = {self.c0}, L = {self.L} m, Domínio: [{self.x_min}, {self.x_max}] m',
                   fontsize=11, bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8))
        
        plt.tight_layout()
        
        # Salvar figura
        filename = 'figuras/comparacao_final_completa.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Figura comparativa salva: {filename}")
        
        plt.show()
    
    def gerar_resultados_quantitativos(self, casos_info, tempos):
        """
        Gera tabela com resultados quantitativos detalhados.
        """
        print("\nGerando resultados quantitativos...")
        
        resultados = []
        t_analise = 5.0
        
        for info in casos_info:
            nome_caso = info['nome']
            u_bar = info['u_bar']
            D = info['D']
            tipo = info['tipo']
            
            # Calcular solução para análise quantitativa
            if D <= 1e-6:
                c = self.solucao_adveccao_pura(self.x, t_analise, u_bar)
            elif u_bar <= 1e-6:
                c = self.solucao_difusao_pura(self.x, t_analise, D)
            else:
                c = self.solucao_adveccao_difusao(self.x, t_analise, u_bar, D)
            
            # Análise estatística
            massa_total = np.trapz(c, self.x)
            centro_massa = np.trapz(self.x * c, self.x) / massa_total if massa_total > 0 else 0
            variancia = np.trapz((self.x - centro_massa)**2 * c, self.x) / massa_total if massa_total > 0 else 0
            desvio_padrao = np.sqrt(variancia)
            concentracao_maxima = np.max(c)
            
            # Velocidade efetiva (para validação)
            if len(tempos) > 1 and u_bar > 0:
                c_inicial = self.solucao_adveccao_pura(self.x, 0, u_bar) if D <= 1e-6 else np.where((self.x > -self.L) & (self.x < self.L), self.c0, 0.0)
                centro_inicial = np.trapz(self.x * c_inicial, self.x) / np.trapz(c_inicial, self.x)
                velocidade_efetiva = (centro_massa - centro_inicial) / t_analise
            else:
                velocidade_efetiva = 0
            
            resultados.append({
                'Caso': nome_caso,
                'Tipo': tipo,
                'u (m/s)': f"{u_bar:.1f}",
                'D (m²/s)': f"{D:.1e}",
                'Centro (m)': f"{centro_massa:.2f}",
                'sigma (m)': f"{desvio_padrao:.2f}",
                'c_max': f"{concentracao_maxima:.3f}",
                'Massa': f"{massa_total:.3f}",
                'v_eff (m/s)': f"{velocidade_efetiva:.3f}"
            })
        
        # Criar DataFrame
        df_resultados = pd.DataFrame(resultados)
        
        # Exibir tabela
        print("\n" + "=" * 120)
        print(f"TABELA DE RESULTADOS QUANTITATIVOS - t = {t_analise} s")
        print("=" * 120)
        print(df_resultados.to_string(index=False))
        print("=" * 120)
        
        # Análise da conservação de massa
        print("\nANÁLISE DA CONSERVAÇÃO DE MASSA:")
        print("-" * 60)
        massa_inicial = 2 * self.L * self.c0
        print(f"Massa inicial teórica: {massa_inicial:.3f}")
        print("Massa final calculada:")
        for resultado in resultados:
            massa_final = float(resultado['Massa'])
            erro_percentual = abs(massa_final - massa_inicial) / massa_inicial * 100
            status = "✓ OK" if erro_percentual < 1.0 else "⚠ ATENÇÃO"
            print(f"  Caso {resultado['Caso']}: {resultado['Massa']} (erro: {erro_percentual:.2f}%) {status}")
        
        # Resultados exibidos apenas no console
        
        return df_resultados
    

    

    
    def executar_analise_completa(self):
        """
        Executa toda a análise do trabalho.
        """
        # Definir casos de estudo
        casos = {
            'A': {
                'u_bar': 1.0, 
                'D': 1e-9, 
                'descricao': 'Advecção Pura'
            },
            'B': {
                'u_bar': 0.0, 
                'D': 0.5, 
                'descricao': 'Difusão Pura'
            },
            'C': {
                'u_bar': 1.0, 
                'D': 1e-2, 
                'descricao': 'Advecção Dominante'
            },
            'D': {
                'u_bar': 0.5, 
                'D': 1e-1, 
                'descricao': 'Difusão Relevante'
            }
        }
        
        tempos = [0, 2.5, 5.0]
        
        print(f"\nIniciando análise de {len(casos)} casos com tempos: {tempos} s")
        
        # Análise individual dos casos
        casos_info = []
        for nome_caso, params in casos.items():
            info = self.analisar_caso_individual(
                nome_caso, 
                params['u_bar'], 
                params['D'], 
                tempos, 
                params['descricao']
            )
            casos_info.append(info)
        
        # Análise comparativa final
        self.analise_comparativa_final(casos_info)
        
        # Resultados quantitativos
        df_resultados = self.gerar_resultados_quantitativos(casos_info, tempos)
        

        
        # Análise concluída
        
        print("\nVerifique o diretório 'figuras/' para os gráficos gerados.")

def main():
    """
    Função principal que executa toda a análise.
    """
    try:
        # Criar instância da análise
        analise = AnaliseAdveccaoDifusao()
        
        # Executar análise completa
        analise.executar_analise_completa()
        
    except Exception as e:
        print(f"\nERRO durante a execução: {e}")
        print("Verifique as dependências e tente novamente.")
        return 1
    
    return 0

if __name__ == "__main__":
    import sys
    sys.exit(main())
