import React from 'react';
import { motion, useReducedMotion } from 'framer-motion';

const FeaturePanel = ({ features, driverName, error, missingFields = [] }) => {
  const shouldReduceMotion = useReducedMotion();
  if (error) {
    return (
      <div className="bg-white backdrop-blur-md rounded-lg shadow-xl p-6 transition-all">
        <div className="text-center text-red-600 font-semibold">⚠️ {error}</div>
      </div>
    );
  }
  if (!features || features.length === 0) {
    return (
      <motion.div
        className="bg-blue-50 backdrop-blur-md border border-blue-300 p-4 rounded-lg shadow-xl transition-all"
        aria-live="polite"
        initial={shouldReduceMotion ? false : { opacity: 0, y: 40 }}
        animate={shouldReduceMotion ? {} : { opacity: 1, y: 0 }}
        exit={shouldReduceMotion ? {} : { opacity: 0, y: 40 }}
        transition={{ type: 'spring', stiffness: 80, damping: 18 }}
        tabIndex={0}
      >
        <p className="text-center text-sm italic text-gray-700 py-4">No feature data available for this race.</p>
      </motion.div>
    );
  }
  // Find the driver's features
  const driverFeatures = features.find(f => f.driver === driverName) || features[0];

  const formatValue = (value, type = 'text') => {
    if (value === null || value === undefined) return 'N/A';
    switch (type) {
      case 'time':
        if (value >= 999) return 'No time set';
        return typeof value === 'number' ? `${value.toFixed(3)}s` : value;
      case 'percentage':
        return typeof value === 'number' ? `${(value * 100).toFixed(1)}%` : value;
      case 'position':
        return typeof value === 'number' ? `${value}${{ 1: 'st', 2: 'nd', 3: 'rd', 21: 'st', 22: 'nd', 23: 'rd' }[value] || 'th'}` : value;
      case 'gap':
        return `+${value.toFixed(2)}%`;
      case 'average':
        return value.toFixed(1);
      default:
        return value;
    }
  };

  const featureCategories = [
    {
      title: 'Qualifying',
      icon: '🏁',
      features: [
        { key: 'grid_position', label: 'Grid position', type: 'position' },
        { key: 'qualifying_time', label: 'Qualifying time', type: 'time' },
        { key: 'qualifying_gap_pct', label: 'Gap to fastest', type: 'gap' }
      ]
    },
    {
      title: 'Season form',
      icon: '📈',
      features: [
        { key: 'driver_points_share', label: "Points vs. top driver", type: 'percentage' },
        { key: 'team_points_share', label: "Points vs. top team", type: 'percentage' },
        { key: 'recent_finish', label: 'Average of last 3 finishes', type: 'average' }
      ]
    }
  ];

  return (
    <motion.div
      className="bg-blue-50 backdrop-blur-md border border-blue-300 p-4 rounded-lg shadow-xl transition-all duration-300 hover:scale-[1.02] hover:shadow-2xl focus-within:scale-[1.02] focus-within:shadow-2xl"
      aria-live="polite"
      initial={shouldReduceMotion ? false : { opacity: 0, y: 40 }}
      animate={shouldReduceMotion ? {} : { opacity: 1, y: 0 }}
      exit={shouldReduceMotion ? {} : { opacity: 0, y: 40 }}
      transition={{ type: 'spring', stiffness: 80, damping: 18 }}
      tabIndex={0}
    >
      <h2 className="text-xl font-bold text-blue-900 mb-4 flex items-center">📊 What the model saw</h2>
      {driverName && (
        <div className="mb-6 p-4 bg-blue-100 rounded-lg">
          <h3 className="text-lg font-semibold text-blue-800 mb-2">Predicted winner</h3>
          <p className="text-blue-600 font-medium">{driverName}</p>
        </div>
      )}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 mb-6">
        {featureCategories.map((category, categoryIndex) => (
          <div key={categoryIndex} className="border border-gray-200 rounded-lg p-4 bg-white transition hover:bg-gray-50">
            <h3 className="text-lg font-semibold text-gray-800 mb-4 flex items-center">
              <span className="mr-2">{category.icon}</span>
              {category.title}
            </h3>
            <div className="grid grid-cols-1 gap-4">
              {category.features.map((feature, featureIndex) => (
                <div key={featureIndex} className={`bg-gray-50 p-3 rounded-lg${missingFields.includes(feature.key) ? ' border-2 border-yellow-400' : ''}`} aria-label={feature.label + (missingFields.includes(feature.key) ? ' (missing)' : '')}>
                  <div className="text-sm text-gray-700 font-medium mb-1">
                    {feature.label} {missingFields.includes(feature.key) && <span className="text-yellow-600" title="Missing or default value">⚠️</span>}
                  </div>
                  <div className={`text-lg font-semibold ${missingFields.includes(feature.key) ? 'text-yellow-700' : 'text-black'}`}> 
                    {formatValue(driverFeatures[feature.key], feature.type)}
                  </div>
                </div>
              ))}
            </div>
          </div>
        ))}
      </div>
      {driverFeatures.final_position && (
        <p className="text-center font-semibold text-blue-900">
          Actual result: finished {formatValue(driverFeatures.final_position, 'position')}
        </p>
      )}
    </motion.div>
  );
};

export default FeaturePanel; 