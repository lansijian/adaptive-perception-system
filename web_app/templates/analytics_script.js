// 智能统计分析模块
class AnalyticsDashboard {
    constructor() {
        this.stats = {
            totalDetections: 1247,
            avgAccuracy: 89.2,
            avgLatency: 6.4,
            todayDetections: 156,
            categories: {
                '塑料瓶': 437,
                '纸张': 349,
                '金属罐': 274,
                '其他': 187
            },
            performanceHistory: []
        };
        
        this.pieChart = null;
        this.lineChart = null;
        
        this.init();
    }
    
    init() {
        // 生成模拟历史数据
        this.generateHistoryData();
        
        // 初始化图表
        this.initPieChart();
        this.initLineChart();
        
        // 绑定事件
        this.bindEvents();
        
        // 启动实时更新
        this.startRealTimeUpdate();
    }
    
    generateHistoryData() {
        // 生成过去7天的性能数据
        const days = ['周一', '周二', '周三', '周四', '周五', '周六', '周日'];
        this.stats.performanceHistory = days.map((day, index) => ({
            day: day,
            accuracy: 85 + Math.random() * 5 + index * 0.3,
            latency: 8 - index * 0.2 + Math.random() * 0.5,
            detections: 120 + Math.floor(Math.random() * 60)
        }));
    }
    
    initPieChart() {
        const ctx = document.getElementById('category-pie-chart');
        if (!ctx) return;
        
        const data = Object.values(this.stats.categories);
        const labels = Object.keys(this.stats.categories);
        
        this.pieChart = new Chart(ctx, {
            type: 'doughnut',
            data: {
                labels: labels,
                datasets: [{
                    data: data,
                    backgroundColor: [
                        'rgba(6, 182, 212, 0.8)',   // cyan
                        'rgba(34, 197, 94, 0.8)',   // green
                        'rgba(251, 146, 60, 0.8)',  // orange
                        'rgba(168, 85, 247, 0.8)'   // purple
                    ],
                    borderColor: [
                        'rgba(6, 182, 212, 1)',
                        'rgba(34, 197, 94, 1)',
                        'rgba(251, 146, 60, 1)',
                        'rgba(168, 85, 247, 1)'
                    ],
                    borderWidth: 2,
                    hoverOffset: 10
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        display: false
                    },
                    tooltip: {
                        backgroundColor: 'rgba(0, 0, 0, 0.8)',
                        titleColor: '#fff',
                        bodyColor: '#06b6d4',
                        borderColor: '#06b6d4',
                        borderWidth: 1,
                        padding: 12,
                        displayColors: true,
                        callbacks: {
                            label: function(context) {
                                const label = context.label || '';
                                const value = context.parsed;
                                const total = context.dataset.data.reduce((a, b) => a + b, 0);
                                const percentage = ((value / total) * 100).toFixed(1);
                                return `${label}: ${value}次 (${percentage}%)`;
                            }
                        }
                    }
                },
                animation: {
                    animateRotate: true,
                    animateScale: true,
                    duration: 1500,
                    easing: 'easeInOutQuart'
                }
            }
        });
    }
    
    initLineChart() {
        const ctx = document.getElementById('performance-line-chart');
        if (!ctx) return;
        
        const labels = this.stats.performanceHistory.map(d => d.day);
        const accuracyData = this.stats.performanceHistory.map(d => d.accuracy);
        const latencyData = this.stats.performanceHistory.map(d => d.latency);
        
        this.lineChart = new Chart(ctx, {
            type: 'line',
            data: {
                labels: labels,
                datasets: [
                    {
                        label: '准确率 (%)',
                        data: accuracyData,
                        borderColor: 'rgba(34, 197, 94, 1)',
                        backgroundColor: 'rgba(34, 197, 94, 0.1)',
                        borderWidth: 3,
                        fill: true,
                        tension: 0.4,
                        pointRadius: 5,
                        pointHoverRadius: 8,
                        pointBackgroundColor: 'rgba(34, 197, 94, 1)',
                        pointBorderColor: '#fff',
                        pointBorderWidth: 2
                    },
                    {
                        label: '延迟 (ms)',
                        data: latencyData,
                        borderColor: 'rgba(168, 85, 247, 1)',
                        backgroundColor: 'rgba(168, 85, 247, 0.1)',
                        borderWidth: 3,
                        fill: true,
                        tension: 0.4,
                        pointRadius: 5,
                        pointHoverRadius: 8,
                        pointBackgroundColor: 'rgba(168, 85, 247, 1)',
                        pointBorderColor: '#fff',
                        pointBorderWidth: 2,
                        yAxisID: 'y1'
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                interaction: {
                    mode: 'index',
                    intersect: false
                },
                plugins: {
                    legend: {
                        display: true,
                        position: 'top',
                        labels: {
                            color: '#9ca3af',
                            font: {
                                size: 12,
                                weight: 'bold'
                            },
                            usePointStyle: true,
                            padding: 15
                        }
                    },
                    tooltip: {
                        backgroundColor: 'rgba(0, 0, 0, 0.8)',
                        titleColor: '#fff',
                        bodyColor: '#06b6d4',
                        borderColor: '#06b6d4',
                        borderWidth: 1,
                        padding: 12
                    }
                },
                scales: {
                    x: {
                        grid: {
                            color: 'rgba(255, 255, 255, 0.05)',
                            drawBorder: false
                        },
                        ticks: {
                            color: '#9ca3af',
                            font: {
                                size: 11
                            }
                        }
                    },
                    y: {
                        type: 'linear',
                        display: true,
                        position: 'left',
                        grid: {
                            color: 'rgba(255, 255, 255, 0.05)',
                            drawBorder: false
                        },
                        ticks: {
                            color: '#22c55e',
                            font: {
                                size: 11
                            },
                            callback: function(value) {
                                return value.toFixed(1) + '%';
                            }
                        },
                        min: 80,
                        max: 95
                    },
                    y1: {
                        type: 'linear',
                        display: true,
                        position: 'right',
                        grid: {
                            drawOnChartArea: false
                        },
                        ticks: {
                            color: '#a855f7',
                            font: {
                                size: 11
                            },
                            callback: function(value) {
                                return value.toFixed(1) + 'ms';
                            }
                        },
                        min: 5,
                        max: 10
                    }
                },
                animation: {
                    duration: 1500,
                    easing: 'easeInOutQuart'
                }
            }
        });
    }
    
    bindEvents() {
        // 导出报告
        const exportBtn = document.getElementById('export-stats');
        if (exportBtn) {
            exportBtn.addEventListener('click', () => this.exportReport());
        }
        
        // 刷新数据
        const refreshBtn = document.getElementById('refresh-stats');
        if (refreshBtn) {
            refreshBtn.addEventListener('click', () => this.refreshData());
        }
    }
    
    exportReport() {
        // 生成CSV数据
        const csvData = this.generateCSV();
        
        // 创建下载链接
        const blob = new Blob([csvData], { type: 'text/csv;charset=utf-8;' });
        const link = document.createElement('a');
        const url = URL.createObjectURL(blob);
        
        link.setAttribute('href', url);
        link.setAttribute('download', `V2-DTFN_统计报告_${new Date().toLocaleDateString()}.csv`);
        link.style.visibility = 'hidden';
        
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
        
        // 显示成功提示
        this.showNotification('报告导出成功！', 'success');
    }
    
    generateCSV() {
        let csv = '日期,准确率(%),延迟(ms),检测次数\n';
        this.stats.performanceHistory.forEach(data => {
            csv += `${data.day},${data.accuracy.toFixed(2)},${data.latency.toFixed(2)},${data.detections}\n`;
        });
        
        csv += '\n垃圾分类,检测次数,占比(%)\n';
        const total = Object.values(this.stats.categories).reduce((a, b) => a + b, 0);
        Object.entries(this.stats.categories).forEach(([category, count]) => {
            const percentage = ((count / total) * 100).toFixed(1);
            csv += `${category},${count},${percentage}\n`;
        });
        
        return csv;
    }
    
    refreshData() {
        // 模拟数据更新
        this.stats.totalDetections += Math.floor(Math.random() * 10);
        this.stats.todayDetections += Math.floor(Math.random() * 5);
        this.stats.avgAccuracy = Math.min(95, this.stats.avgAccuracy + (Math.random() - 0.5) * 0.5);
        this.stats.avgLatency = Math.max(5, this.stats.avgLatency + (Math.random() - 0.5) * 0.2);
        
        // 更新分类数据
        Object.keys(this.stats.categories).forEach(key => {
            this.stats.categories[key] += Math.floor(Math.random() * 3);
        });
        
        // 更新显示
        this.updateDisplay();
        
        // 更新图表
        this.updateCharts();
        
        // 显示提示
        this.showNotification('数据已刷新！', 'success');
    }
    
    updateDisplay() {
        // 更新统计卡片
        const elements = {
            'total-detections': this.stats.totalDetections.toLocaleString(),
            'avg-accuracy': this.stats.avgAccuracy.toFixed(1) + '%',
            'avg-latency': this.stats.avgLatency.toFixed(1) + 'ms',
            'today-detections': this.stats.todayDetections
        };
        
        Object.entries(elements).forEach(([id, value]) => {
            const el = document.getElementById(id);
            if (el) {
                // 数字动画
                this.animateValue(el, value);
            }
        });
    }
    
    animateValue(element, newValue) {
        element.style.transform = 'scale(1.2)';
        element.style.color = '#06b6d4';
        
        setTimeout(() => {
            element.textContent = newValue;
            element.style.transform = 'scale(1)';
            element.style.color = '';
        }, 200);
    }
    
    updateCharts() {
        // 更新饼图
        if (this.pieChart) {
            this.pieChart.data.datasets[0].data = Object.values(this.stats.categories);
            this.pieChart.update('active');
        }
        
        // 重新生成历史数据并更新折线图
        this.generateHistoryData();
        if (this.lineChart) {
            this.lineChart.data.datasets[0].data = this.stats.performanceHistory.map(d => d.accuracy);
            this.lineChart.data.datasets[1].data = this.stats.performanceHistory.map(d => d.latency);
            this.lineChart.update('active');
        }
    }
    
    startRealTimeUpdate() {
        // 每30秒自动更新一次数据
        setInterval(() => {
            this.stats.totalDetections += Math.floor(Math.random() * 3);
            this.stats.todayDetections += Math.floor(Math.random() * 2);
            this.updateDisplay();
        }, 30000);
    }
    
    showNotification(message, type = 'info') {
        // 创建通知元素
        const notification = document.createElement('div');
        notification.className = `fixed top-4 right-4 z-50 px-6 py-4 rounded-xl shadow-2xl transform translate-x-0 transition-all duration-500 ${
            type === 'success' ? 'bg-green-500' : 'bg-blue-500'
        }`;
        notification.innerHTML = `
            <div class="flex items-center gap-3 text-white">
                <i data-lucide="${type === 'success' ? 'check-circle' : 'info'}" class="w-5 h-5"></i>
                <span class="font-bold">${message}</span>
            </div>
        `;
        
        document.body.appendChild(notification);
        lucide.createIcons();
        
        // 3秒后移除
        setTimeout(() => {
            notification.style.transform = 'translateX(400px)';
            setTimeout(() => notification.remove(), 500);
        }, 3000);
    }
    
    // 供外部调用：更新统计数据
    updateStats(detectionResult) {
        this.stats.totalDetections++;
        this.stats.todayDetections++;
        
        // 更新分类统计
        if (detectionResult && detectionResult.category) {
            const category = detectionResult.category;
            if (this.stats.categories[category] !== undefined) {
                this.stats.categories[category]++;
            }
        }
        
        // 更新显示和图表
        this.updateDisplay();
        this.updateCharts();
    }
}

// 初始化统计分析模块
let analyticsDashboard = null;

document.addEventListener('DOMContentLoaded', function() {
    // 延迟初始化，确保Chart.js已加载
    setTimeout(() => {
        if (typeof Chart !== 'undefined') {
            analyticsDashboard = new AnalyticsDashboard();
        }
    }, 1000);
});
