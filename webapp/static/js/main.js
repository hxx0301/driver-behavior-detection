/**
 * 驾驶行为检测系统 - 主JavaScript文件
 */

// 全局变量
let socket = null;
let isConnected = false;
let currentStats = {};

// 页面加载完成后执行
$(document).ready(function() {
    // 初始化Socket.IO连接
    initSocket();

    // 初始化工具提示
    initTooltips();

    // 加载初始数据
    loadInitialData();
});

/**
 * 初始化Socket.IO连接
 */
function initSocket() {
    socket = io();

    socket.on('connect', function() {
        console.log('Connected to server');
        isConnected = true;
        showNotification('success', '已连接到服务器');
    });

    socket.on('disconnect', function() {
        console.log('Disconnected from server');
        isConnected = false;
        showNotification('warning', '与服务器断开连接');
    });

    socket.on('error', function(data) {
        console.error('Socket error:', data);
        showNotification('error', data.message || '发生错误');
    });
}

/**
 * 初始化工具提示
 */
function initTooltips() {
    $('[data-toggle="tooltip"]').tooltip();
}

/**
 * 加载初始数据
 */
function loadInitialData() {
    // 加载行为类别
    $.get('/api/behavior_classes', function(data) {
        window.behaviorClasses = data.classes;
        window.behaviorNamesCN = data.names_cn;
    });

    // 加载告警统计
    loadAlertStats();
}

/**
 * 加载告警统计
 */
function loadAlertStats() {
    $.get('/api/alert_stats', function(stats) {
        currentStats = stats;
        updateAlertStats(stats);
    });
}

/**
 * 更新告警统计显示
 */
function updateAlertStats(stats) {
    $('#totalAlerts').text(stats.total_alerts || 0);
    $('#todayAlerts').text(stats.last_24h || 0);
}

/**
 * 显示通知
 */
function showNotification(type, message) {
    const alertClass = type === 'success' ? 'alert-success' :
                      type === 'warning' ? 'alert-warning' :
                      type === 'error' ? 'alert-danger' : 'alert-info';

    const notification = `
        <div class="alert ${alertClass} alert-dismissible fade show" role="alert">
            ${message}
            <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
        </div>
    `;

    $('#notificationArea').html(notification);

    // 自动关闭
    setTimeout(function() {
        $('.alert').alert('close');
    }, 5000);
}

/**
 * 格式化时间
 */
function formatTimestamp(timestamp) {
    const date = new Date(timestamp);
    return date.toLocaleString('zh-CN', {
        year: 'numeric',
        month: '2-digit',
        day: '2-digit',
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit'
    });
}

/**
 * 格式化文件大小
 */
function formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';

    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB', 'TB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));

    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

/**
 * 下载文件
 */
function downloadFile(url, filename) {
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
}

/**
 * 复制到剪贴板
 */
function copyToClipboard(text) {
    navigator.clipboard.writeText(text).then(function() {
        showNotification('success', '已复制到剪贴板');
    }, function() {
        showNotification('error', '复制失败');
    });
}

/**
 * 导出数据为CSV
 */
function exportToCSV(data, filename) {
    const csv = convertToCSV(data);
    const blob = new Blob([csv], { type: 'text/csv' });
    const url = window.URL.createObjectURL(blob);
    downloadFile(url, filename);
    window.URL.revokeObjectURL(url);
}

/**
 * 转换为CSV格式
 */
function convertToCSV(data) {
    if (!data || !data.length) return '';

    const headers = Object.keys(data[0]);
    const csv = [
        headers.join(','),
        ...data.map(row => headers.map(field => JSON.stringify(row[field])).join(','))
    ].join('\n');

    return csv;
}

/**
 * 创建图表
 */
function createChart(ctx, type, data, options) {
    return new Chart(ctx, {
        type: type,
        data: data,
        options: options
    });
}

/**
 * 更新图表
 */
function updateChart(chart, newData) {
    chart.data = newData;
    chart.update();
}

/**
 * 获取URL参数
 */
function getUrlParameter(name) {
    const urlParams = new URLSearchParams(window.location.search);
    return urlParams.get(name);
}

/**
 * 防抖函数
 */
function debounce(func, wait) {
    let timeout;
    return function executedFunction(...args) {
        const later = () => {
            clearTimeout(timeout);
            func(...args);
        };
        clearTimeout(timeout);
        timeout = setTimeout(later, wait);
    };
}

/**
 * 节流函数
 */
function throttle(func, limit) {
    let inThrottle;
    return function() {
        const args = arguments;
        const context = this;
        if (!inThrottle) {
            func.apply(context, args);
            inThrottle = true;
            setTimeout(() => inThrottle = false, limit);
        }
    };
}